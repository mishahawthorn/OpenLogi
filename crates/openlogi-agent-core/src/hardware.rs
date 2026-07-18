//! Hardware-side actions invoked from both the GPUI thread (slider release)
//! and the OS-event hook thread (bound button press).
//!
//! Each call spawns a one-shot tokio runtime on a dedicated OS thread —
//! cheap at the cadence these fire at (≤ once per slider release / button
//! press) and avoids holding a long-lived async runtime alongside GPUI's
//! executor.
//!
//! When the HID++ capture session already has the target device open, these
//! reuse that channel ([`openlogi_hid::CaptureChannel`]) instead of
//! re-enumerating and opening a fresh one — the dominant cost of a write. The
//! transient open is kept as a fallback for callers (e.g. the CGEventTap hook)
//! firing while no session is connected.

use std::future::Future;
use std::time::Duration;

use openlogi_core::config::Lighting;
use openlogi_hid::{
    CaptureChannel, DeviceRoute, DpiInfo, HidppFeatureErrorKind, HidppOperation, ScrollResolution,
    SharedChannel, SmartShiftMode, SmartShiftStatus, WriteError,
};
use tracing::{debug, warn};

/// Upper bound on a single HID++ write. `hidpp` has no request timeout of its
/// own, so without this an asleep / unresponsive device would hang (and leak)
/// this background thread forever; a write to a live device completes in well
/// under a second.
const WRITE_BUDGET: Duration = Duration::from_secs(5);

/// Read the current DPI and supported DPI values on a background worker.
///
/// This helper is intentionally blocking so GPUI callers can run it via
/// `cx.background_spawn` without making the UI thread own a Tokio runtime.
pub fn read_dpi_info_blocking(target: &DeviceRoute) -> Result<DpiInfo, WriteError> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| WriteError::RuntimeInit {
            message: e.to_string(),
        })?;

    rt.block_on(async {
        tokio::time::timeout(WRITE_BUDGET, openlogi_hid::get_dpi_info(target))
            .await
            .map_err(|_| WriteError::RequestTimedOut {
                operation: HidppOperation::ReadDpiCapabilities,
            })?
    })
}

/// Clone out the capture session's channel when it reaches `route`. `None` when
/// no capture session is connected or the open channel points at a different
/// device.
fn reusable_channel(
    capture: Option<&CaptureChannel>,
    route: &DeviceRoute,
) -> Option<SharedChannel> {
    capture?
        .read()
        .ok()
        .and_then(|slot| (*slot).clone())
        .filter(|chan| chan.matches(route))
}

/// Spawn an OS thread that toggles SmartShift (free ↔ ratchet) on the
/// device at `target` via `openlogi_hid::toggle_smartshift`. Returns
/// immediately; failures (incl. devices that expose neither `0x2111` nor
/// the older `0x2110` SmartShift feature) are logged.
pub fn toggle_smartshift_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
) {
    let Some(target) = target else {
        debug!("no target device — SmartShift toggle skipped");
        return;
    };
    let shared = reusable_channel(capture, &target);
    let reused = shared.is_some();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                warn!(error = %e, "tokio runtime init failed; SmartShift toggle skipped");
                return;
            }
        };
        let result = rt.block_on(async {
            tokio::time::timeout(WRITE_BUDGET, async {
                match &shared {
                    Some(shared) => openlogi_hid::toggle_smartshift_on(shared).await,
                    None => openlogi_hid::toggle_smartshift(&target).await,
                }
            })
            .await
        });
        let index = target.device_index();
        match result {
            Ok(Ok(mode)) => debug!(index, ?mode, reused, "SmartShift toggled"),
            Ok(Err(e)) => warn!(error = ?e, "SmartShift toggle failed"),
            Err(_) => warn!(
                index,
                "SmartShift toggle timed out (device asleep/unresponsive)"
            ),
        }
    });
}

/// Read the device's current SmartShift configuration (wheel mode +
/// auto-disengage threshold + tunable torque) on a background worker.
///
/// Blocking, like [`read_dpi_info_blocking`], so the SmartShift panel can run
/// it off a dedicated OS thread without the UI thread owning a Tokio runtime.
pub fn read_smartshift_status_blocking(
    target: &DeviceRoute,
) -> Result<SmartShiftStatus, WriteError> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| WriteError::RuntimeInit {
            message: e.to_string(),
        })?;

    rt.block_on(async {
        tokio::time::timeout(WRITE_BUDGET, openlogi_hid::get_smartshift_status(target))
            .await
            .map_err(|_| WriteError::RequestTimedOut {
                operation: HidppOperation::ReadSmartShift,
            })?
    })
}

/// Spawn an OS thread that writes a full SmartShift configuration to the device
/// at `target` via [`openlogi_hid::set_smartshift`]. Returns immediately;
/// failures (incl. devices that expose neither `0x2111` nor the older `0x2110`
/// SmartShift feature) are logged.
///
/// `target == None` is a no-op (dev environment without a real device).
pub fn write_smartshift_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
    mode: SmartShiftMode,
    auto_disengage: u8,
    tunable_torque: u8,
) {
    let Some(target) = target else {
        debug!("no target device — SmartShift write skipped");
        return;
    };
    let shared = reusable_channel(capture, &target);
    let reused = shared.is_some();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                warn!(error = %e, "tokio runtime init failed; SmartShift write skipped");
                return;
            }
        };
        let result = rt.block_on(async {
            tokio::time::timeout(WRITE_BUDGET, async {
                match &shared {
                    Some(shared) => {
                        openlogi_hid::set_smartshift_on(
                            shared,
                            mode,
                            auto_disengage,
                            tunable_torque,
                        )
                        .await
                    }
                    None => {
                        openlogi_hid::set_smartshift(&target, mode, auto_disengage, tunable_torque)
                            .await
                    }
                }
            })
            .await
        });
        let index = target.device_index();
        match result {
            Ok(Ok(())) => debug!(
                index,
                ?mode,
                auto_disengage,
                tunable_torque,
                reused,
                "SmartShift config written"
            ),
            Ok(Err(e)) => warn!(error = ?e, "SmartShift write failed"),
            Err(_) => warn!(
                index,
                "SmartShift write timed out (device asleep/unresponsive)"
            ),
        }
    });
}

/// Spawn an OS thread that writes `dpi` to the device at `target` via
/// `openlogi_hid::set_dpi`. Returns immediately; failures are logged.
///
/// `target == None` is a no-op (dev environment without a real device).
pub fn write_dpi_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
    dpi: u32,
) {
    let Some(target) = target else {
        debug!(dpi, "no target device — DPI write skipped");
        return;
    };
    let shared = reusable_channel(capture, &target);
    let reused = shared.is_some();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                warn!(error = %e, "tokio runtime init failed; DPI write skipped");
                return;
            }
        };
        // All device-supported DPI values fit in HID++'s u16 wire field; a
        // larger value is a caller bug and must not be clamped onto the device.
        let Ok(dpi_u16) = u16::try_from(dpi) else {
            warn!(dpi, "DPI exceeds the HID++ u16 wire field; write skipped");
            return;
        };
        let result = rt.block_on(async {
            tokio::time::timeout(WRITE_BUDGET, async {
                match &shared {
                    Some(shared) => openlogi_hid::set_dpi_on(shared, dpi_u16).await,
                    None => openlogi_hid::set_dpi(&target, dpi_u16).await,
                }
            })
            .await
        });
        match result {
            Ok(Ok(())) => debug!(
                index = target.device_index(),
                dpi = dpi_u16,
                reused,
                "DPI written to device"
            ),
            Ok(Err(e)) => warn!(error = ?e, "DPI write failed"),
            Err(_) => warn!(
                dpi = dpi_u16,
                "DPI write timed out (device asleep/unresponsive)"
            ),
        }
    });
}

#[derive(Debug, Clone, Copy)]
enum ScrollWheelModeChange {
    Resolution(ScrollResolution),
    Inversion(bool),
    ResolutionAndInversion {
        resolution: ScrollResolution,
        inverted: bool,
    },
}

/// Spawn an OS thread that reconciles the configured native HiResWheel mode.
///
/// `resolution == None` preserves the current device resolution;
/// `inverted == None` preserves the current inversion bit. At least one field
/// must be set by the caller. Unsupported devices are expected and only logged
/// at debug level.
pub fn write_scroll_wheel_mode_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
    resolution: Option<ScrollResolution>,
    inverted: Option<bool>,
) {
    let Some(target) = target else {
        debug!(
            ?resolution,
            ?inverted,
            "no target device — wheel mode write skipped"
        );
        return;
    };
    let change = match (resolution, inverted) {
        (Some(resolution), Some(inverted)) => ScrollWheelModeChange::ResolutionAndInversion {
            resolution,
            inverted,
        },
        (Some(resolution), None) => ScrollWheelModeChange::Resolution(resolution),
        (None, Some(inverted)) => ScrollWheelModeChange::Inversion(inverted),
        (None, None) => {
            debug!("no configured wheel mode fields — write skipped");
            return;
        }
    };
    let shared = reusable_channel(capture, &target);
    let reused = shared.is_some();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                warn!(error = %e, "tokio runtime init failed; wheel mode write skipped");
                return;
            }
        };
        let result = rt.block_on(async {
            tokio::time::timeout(WRITE_BUDGET, async {
                match (change, &shared) {
                    (
                        ScrollWheelModeChange::ResolutionAndInversion {
                            resolution,
                            inverted,
                        },
                        Some(shared),
                    ) => openlogi_hid::set_scroll_wheel_mode_on(shared, resolution, inverted)
                        .await
                        .map(|_| ()),
                    (
                        ScrollWheelModeChange::ResolutionAndInversion {
                            resolution,
                            inverted,
                        },
                        None,
                    ) => openlogi_hid::set_scroll_wheel_mode(&target, resolution, inverted)
                        .await
                        .map(|_| ()),
                    (ScrollWheelModeChange::Resolution(resolution), Some(shared)) => {
                        openlogi_hid::set_scroll_resolution_on(shared, resolution)
                            .await
                            .map(|_| ())
                    }
                    (ScrollWheelModeChange::Resolution(resolution), None) => {
                        openlogi_hid::set_scroll_resolution(&target, resolution)
                            .await
                            .map(|_| ())
                    }
                    (ScrollWheelModeChange::Inversion(inverted), Some(shared)) => {
                        openlogi_hid::set_scroll_inversion_on(shared, inverted).await
                    }
                    (ScrollWheelModeChange::Inversion(inverted), None) => {
                        openlogi_hid::set_scroll_inversion(&target, inverted).await
                    }
                }
            })
            .await
        });
        let index = target.device_index();
        match result {
            Ok(Ok(())) => debug!(
                index,
                ?resolution,
                ?inverted,
                reused,
                "native wheel mode written"
            ),
            Ok(Err(WriteError::FeatureUnsupported { feature_hex })) => debug!(
                index,
                ?resolution,
                ?inverted,
                feature = format_args!("{feature_hex:#06x}"),
                "native wheel mode unsupported"
            ),
            Ok(Err(e)) => warn!(error = ?e, "wheel mode write failed"),
            Err(_) => warn!(
                index,
                ?resolution,
                ?inverted,
                "wheel mode write timed out (device asleep/unresponsive)"
            ),
        }
    });
}

/// Apply `lighting` to the keyboard at `target` on a background thread.
///
/// Resolves the configured colour (scaled by brightness, or black when the
/// lighting is off) and writes every key over HID++ via
/// [`openlogi_hid::set_keyboard_color`]. A `None` target is a no-op (dev runs
/// without a device); failures are logged, not surfaced.
pub fn set_lighting_in_background(target: Option<DeviceRoute>, lighting: &Lighting) {
    let Some(target) = target else {
        debug!("no target device — lighting write skipped");
        return;
    };
    let (r, g, b) = lighting_rgb(lighting);
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                warn!(error = %e, "tokio runtime init failed; lighting write skipped");
                return;
            }
        };
        match rt.block_on(openlogi_hid::set_keyboard_color(&target, r, g, b)) {
            Ok(()) => debug!(r, g, b, "lighting written to keyboard"),
            Err(e) => warn!(error = ?e, "lighting write failed"),
        }
    });
}

/// How many times a wheel-drift correction is retried within one audit before
/// deferring to the next. A drift episode coincides with the device being slow,
/// so a single attempt often times out while a later one lands.
const HEAL_ATTEMPTS: u8 = 3;

/// Read the device's actual `0x2121` wheel mode and, only when it has drifted
/// from the configured one, write it back.
///
/// The reconnect-shaped re-apply triggers ([`crate::orchestrator`]'s
/// `reapply_targets`) cannot see every reset on a Unifying receiver: the node
/// ledger's health is the *receiver's* pairing-count register, which answers
/// even while the paired device naps, and `online` is derived from a device
/// probe whose capabilities are cache-served for `REFRESH_TICKS`. A nap shorter
/// than that cache window therefore produces no offline→online edge at all,
/// while the firmware has already reset the wheel to its default (non-inverted,
/// hi-res) — the mouse scrolls backwards and fast until something re-applies.
/// This audit is trigger-independent: it compares hardware against config and
/// heals the difference regardless of why it drifted.
///
/// Read-gated: the write fires only on real drift, so steady state costs one
/// cheap read and no periodic write collides with active input.
pub fn audit_wheel_drift_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
    want_resolution: Option<ScrollResolution>,
    want_inverted: Option<bool>,
) {
    let Some(target) = target else {
        return;
    };
    if want_resolution.is_none() && want_inverted.is_none() {
        return;
    }
    let capture_slot = capture.cloned();
    let shared = reusable_channel(capture, &target);
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                warn!(error = %e, "tokio runtime init failed; wheel audit skipped");
                return;
            }
        };
        let index = target.device_index();
        let result = rt.block_on(async {
            let mut shared = shared;
            let mut mode = read_wheel_mode(shared.as_ref(), &target).await;
            // A capture session's channel can park on a wedged handle without
            // the session exiting, leaving a dead `SharedChannel` in the shared
            // slot. Every later read and write reuses it and times out, so the
            // agent goes permanently deaf — the wheel stays reset while the
            // device is still perfectly reachable on a fresh channel, and only
            // an agent restart recovers. Drop the poisoned slot and retry once
            // transiently, so other writers stop reusing the dead channel too.
            if shared.is_some() && !matches!(mode, Ok(Ok(_))) {
                warn!(
                    index,
                    "wheel audit failed on the capture channel — dropping the poisoned \
                     channel and retrying on a fresh one"
                );
                if let Some(slot) = capture_slot.as_ref()
                    && let Ok(mut guard) = slot.write()
                {
                    *guard = None;
                }
                shared = None;
                mode = read_wheel_mode(None, &target).await;
            }
            let Ok(Ok(mode)) = mode else {
                return mode;
            };

            let drifted = mode.target != openlogi_hid::ScrollReportingTarget::Native
                || want_inverted.is_some_and(|want| mode.inverted != want)
                || want_resolution.is_some_and(|want| mode.resolution != want);
            if !drifted {
                debug!(index, ?mode, "wheel audit: in sync");
                return Ok(Ok(mode));
            }
            warn!(
                index,
                ?mode,
                ?want_resolution,
                ?want_inverted,
                "WHEEL DRIFT — device wheel reset from its configured mode; correcting"
            );
            // A drift episode is exactly when the device is slow to answer, so a
            // single attempt often times out even though a later one lands.
            for attempt in 1..=HEAL_ATTEMPTS {
                let heal = tokio::time::timeout(
                    WRITE_BUDGET,
                    write_wheel_mode(shared.as_ref(), &target, want_resolution, want_inverted),
                )
                .await;
                match heal {
                    Ok(Ok(())) => {
                        warn!(index, attempt, "wheel drift corrected");
                        break;
                    }
                    Ok(Err(e)) => {
                        warn!(index, attempt, error = ?e, "wheel drift correction failed");
                        break;
                    }
                    Err(_) if attempt == HEAL_ATTEMPTS => {
                        warn!(
                            index,
                            "wheel drift correction timed out — next audit will retry"
                        );
                    }
                    Err(_) => debug!(
                        index,
                        attempt, "wheel drift correction timed out — retrying"
                    ),
                }
            }
            Ok(Ok(mode))
        });
        // A read that keeps failing means the wheel cannot be healed at all,
        // which is precisely the silent failure that hid a permanently-deaf
        // agent — it must be visible at the default log level.
        match result {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => warn!(index, error = ?e, "wheel audit read failed — wheel left unhealed"),
            Err(_) => warn!(index, "wheel audit read timed out — wheel left unhealed"),
        }
    });
}

/// Read the wheel mode, over the capture channel when one is usable.
async fn read_wheel_mode(
    shared: Option<&SharedChannel>,
    target: &DeviceRoute,
) -> Result<Result<openlogi_hid::ScrollWheelMode, WriteError>, tokio::time::error::Elapsed> {
    tokio::time::timeout(WRITE_BUDGET, async {
        match shared {
            Some(shared) => openlogi_hid::get_scroll_wheel_mode_on(shared).await,
            None => openlogi_hid::get_scroll_wheel_mode(target).await,
        }
    })
    .await
}

/// Write back whichever wheel fields are configured, normalizing reporting to
/// native HID. Mirrors [`write_scroll_wheel_mode_in_background`]'s field
/// gating, but awaited so the audit can retry it.
async fn write_wheel_mode(
    shared: Option<&SharedChannel>,
    target: &DeviceRoute,
    resolution: Option<ScrollResolution>,
    inverted: Option<bool>,
) -> Result<(), WriteError> {
    match (resolution, inverted, shared) {
        (Some(resolution), Some(inverted), Some(shared)) => {
            openlogi_hid::set_scroll_wheel_mode_on(shared, resolution, inverted)
                .await
                .map(|_| ())
        }
        (Some(resolution), Some(inverted), None) => {
            openlogi_hid::set_scroll_wheel_mode(target, resolution, inverted)
                .await
                .map(|_| ())
        }
        (Some(resolution), None, Some(shared)) => {
            openlogi_hid::set_scroll_resolution_on(shared, resolution)
                .await
                .map(|_| ())
        }
        (Some(resolution), None, None) => openlogi_hid::set_scroll_resolution(target, resolution)
            .await
            .map(|_| ()),
        (None, Some(inverted), Some(shared)) => {
            openlogi_hid::set_scroll_inversion_on(shared, inverted).await
        }
        (None, Some(inverted), None) => openlogi_hid::set_scroll_inversion(target, inverted).await,
        (None, None, _) => Ok(()),
    }
}

/// Resolve a [`Lighting`] config to an `(r, g, b)` triple: the configured
/// colour scaled by brightness, or black when lighting is off.
fn lighting_rgb(lighting: &Lighting) -> (u8, u8, u8) {
    if !lighting.enabled {
        return (0, 0, 0);
    }
    let (r, g, b) = lighting.color.components();
    let scale =
        |c: u8| u8::try_from(u16::from(c) * u16::from(lighting.brightness) / 100).unwrap_or(c);
    (scale(r), scale(g), scale(b))
}

// Async, awaitable variants used by the IPC server (the GUI routes "apply now"
// / "read" device commands through the agent, which awaits and reports the
// result). Writes reuse the capture session's open channel when it targets the
// same device, exactly like the fire-and-forget `*_in_background` helpers, so
// the daemon never opens a second channel to a device it already holds.

/// Apply `dpi` to `route`, reusing the capture session's channel when possible.
pub async fn apply_dpi(
    capture: &CaptureChannel,
    route: &DeviceRoute,
    dpi: u32,
) -> Result<(), WriteError> {
    // Reject a DPI beyond the HID++ u16 wire field the same way the device
    // itself would reject an out-of-range argument.
    let dpi = u16::try_from(dpi).map_err(|_| WriteError::HidppFeature {
        operation: HidppOperation::WriteDpi,
        feature_hex: 0x2201,
        kind: HidppFeatureErrorKind::OutOfRange,
    })?;
    let shared = reusable_channel(Some(capture), route);
    timed(HidppOperation::WriteDpi, async {
        match &shared {
            Some(shared) => openlogi_hid::set_dpi_on(shared, dpi).await,
            None => openlogi_hid::set_dpi(route, dpi).await,
        }
    })
    .await
}

/// Apply a full SmartShift config to `route` (capture-channel-aware).
pub async fn apply_smartshift(
    capture: &CaptureChannel,
    route: &DeviceRoute,
    mode: SmartShiftMode,
    auto_disengage: u8,
    tunable_torque: u8,
) -> Result<(), WriteError> {
    let shared = reusable_channel(Some(capture), route);
    timed(HidppOperation::WriteSmartShift, async {
        match &shared {
            Some(shared) => {
                openlogi_hid::set_smartshift_on(shared, mode, auto_disengage, tunable_torque).await
            }
            None => openlogi_hid::set_smartshift(route, mode, auto_disengage, tunable_torque).await,
        }
    })
    .await
}

/// Apply a lighting config to the keyboard at `route`.
pub async fn apply_lighting(route: &DeviceRoute, lighting: &Lighting) -> Result<(), WriteError> {
    let (r, g, b) = lighting_rgb(lighting);
    timed(
        HidppOperation::Lighting,
        openlogi_hid::set_keyboard_color(route, r, g, b),
    )
    .await
}

/// Read the current DPI + supported values from `route`.
pub async fn read_dpi(route: &DeviceRoute) -> Result<DpiInfo, WriteError> {
    timed(
        HidppOperation::ReadDpiCapabilities,
        openlogi_hid::get_dpi_info(route),
    )
    .await
}

/// Read the current SmartShift config from `route`.
pub async fn read_smartshift(route: &DeviceRoute) -> Result<SmartShiftStatus, WriteError> {
    timed(
        HidppOperation::ReadSmartShift,
        openlogi_hid::get_smartshift_status(route),
    )
    .await
}

/// Bound any single HID++ call by [`WRITE_BUDGET`] so an asleep / unresponsive
/// device can't hang the awaiting IPC handler indefinitely.
async fn timed<T>(
    operation: HidppOperation,
    fut: impl Future<Output = Result<T, WriteError>>,
) -> Result<T, WriteError> {
    tokio::time::timeout(WRITE_BUDGET, fut)
        .await
        .map_err(|_| WriteError::RequestTimedOut { operation })?
}
