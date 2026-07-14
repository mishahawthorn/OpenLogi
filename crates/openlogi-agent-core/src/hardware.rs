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
    CaptureChannel, DeviceRoute, DpiInfo, HidppOperation, SharedChannel, SmartShiftMode,
    SmartShiftStatus, WriteError,
};
use tracing::{debug, warn};

/// Upper bound on a single HID++ write. `hidpp` has no request timeout of its
/// own, so without this an asleep / unresponsive device would hang (and leak)
/// this background thread forever; a write to a live device completes in well
/// under a second.
const WRITE_BUDGET: Duration = Duration::from_secs(5);

/// How many times a wheel-drift heal write is retried within one audit tick
/// before deferring to the next. A drift episode coincides with the device
/// being slow, so a single attempt often times out while a later one lands.
const HEAL_ATTEMPTS: u8 = 3;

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
        // All device-supported DPI values fit in HID++'s u16 wire field. The
        // saturating fallback exists only for type-system exhaustiveness.
        let dpi_u16 = u16::try_from(dpi).unwrap_or(u16::MAX);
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

/// Spawn an OS thread that writes native vertical-scroll inversion to the
/// device at `target` via HID++ `0x2121`. Unsupported devices are expected and
/// only logged at debug level because not every Logitech device exposes native
/// wheel inversion.
pub fn write_scroll_inversion_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
    inverted: bool,
    force: bool,
) {
    let Some(target) = target else {
        debug!(
            inverted,
            "no target device — scroll inversion write skipped"
        );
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
                warn!(error = %e, "tokio runtime init failed; scroll inversion write skipped");
                return;
            }
        };
        let result = rt.block_on(async {
            tokio::time::timeout(WRITE_BUDGET, async {
                match &shared {
                    Some(shared) => {
                        openlogi_hid::set_scroll_inversion_on(shared, inverted, force).await
                    }
                    None => openlogi_hid::set_scroll_inversion(&target, inverted, force).await,
                }
            })
            .await
        });
        let index = target.device_index();
        match result {
            Ok(Ok(())) => debug!(index, inverted, reused, "native scroll inversion written"),
            Ok(Err(WriteError::FeatureUnsupported { feature_hex })) => debug!(
                index,
                inverted,
                feature = format_args!("{feature_hex:#06x}"),
                "native scroll inversion unsupported"
            ),
            Ok(Err(e)) => warn!(error = ?e, "scroll inversion write failed"),
            Err(_) => warn!(
                index,
                inverted, "scroll inversion write timed out (device asleep/unresponsive)"
            ),
        }
    });
}

/// Volatile-settings drift audit + self-heal.
///
/// Reads the device's actual `0x2121` wheel mode on the capture channel; when
/// it has diverged from the configured intent — the device silently reset its
/// wheel to the firmware default (non-inverted + hi-res) after a HID++ nap /
/// reconnect the software never observed, the confirmed root cause of "scroll
/// reverses + goes fast during active use" — it forces a corrective write
/// (Native + Low + the configured invert) so the wheel heals within one audit
/// interval instead of needing a physical power-cycle.
///
/// Read-gated: the write fires *only* on real drift, never on a matching tick,
/// so the steady-state cost is one cheap `0x2121` read and there is no periodic
/// write to collide with active input (the jitter the earlier blanket-reassert
/// caused). `reused=false` means no capture session held the device, so the
/// read opened a transient channel.
pub fn audit_wheel_drift_in_background(
    capture: Option<&CaptureChannel>,
    target: Option<DeviceRoute>,
    want_inverted: bool,
) {
    let Some(target) = target else {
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
                warn!(error = %e, "tokio runtime init failed; wheel audit skipped");
                return;
            }
        };
        let index = target.device_index();
        let result = rt.block_on(async {
            let state = tokio::time::timeout(WRITE_BUDGET, async {
                match &shared {
                    Some(shared) => openlogi_hid::get_scroll_state_on(shared).await,
                    None => openlogi_hid::get_scroll_state(&target).await,
                }
            })
            .await;
            let Ok(Ok(state)) = state else {
                return state;
            };
            let drift = state.inverted != want_inverted || state.hi_res || !state.native_target;
            if drift {
                warn!(
                    index,
                    reused,
                    actual_inverted = state.inverted,
                    want_inverted,
                    hi_res = state.hi_res,
                    native_target = state.native_target,
                    "WHEEL DRIFT — device wheel reset to default; forcing corrective write"
                );
                // Lean single-write heal (Native + Low + configured invert),
                // retried: a drift episode is exactly when the device is slow, so
                // one attempt often times out even though a later one lands within
                // the same episode (DPI/SmartShift reapplies were getting through
                // alongside). Retry a few times before waiting for the next tick.
                let mut healed = false;
                for attempt in 1..=HEAL_ATTEMPTS {
                    let heal = tokio::time::timeout(WRITE_BUDGET, async {
                        match &shared {
                            Some(shared) => {
                                openlogi_hid::heal_scroll_state_on(shared, want_inverted).await
                            }
                            None => openlogi_hid::heal_scroll_state(&target, want_inverted).await,
                        }
                    })
                    .await;
                    match heal {
                        Ok(Ok(())) => {
                            warn!(index, attempt, "wheel drift healed");
                            healed = true;
                            break;
                        }
                        Ok(Err(e)) => {
                            warn!(index, attempt, error = ?e, "wheel drift heal write failed");
                            break;
                        }
                        Err(_) => {
                            warn!(index, attempt, "wheel drift heal write timed out — retrying");
                        }
                    }
                }
                if !healed {
                    warn!(index, "wheel drift heal exhausted retries — next audit tick will retry");
                }
            } else {
                debug!(
                    index,
                    reused,
                    inverted = state.inverted,
                    "wheel audit: in sync"
                );
            }
            Ok(Ok(state))
        });
        match result {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => debug!(index, reused, error = ?e, "wheel audit read failed"),
            Err(_) => debug!(index, reused, "wheel audit read timed out"),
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

/// Parse `"RRGGBB"` (optionally `#`-prefixed) into an `(r, g, b)` triple.
fn parse_hex(hex: &str) -> (u8, u8, u8) {
    let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0);
    (
        u8::try_from((v >> 16) & 0xff).unwrap_or(0),
        u8::try_from((v >> 8) & 0xff).unwrap_or(0),
        u8::try_from(v & 0xff).unwrap_or(0),
    )
}

/// Resolve a [`Lighting`] config to an `(r, g, b)` triple: the configured hex
/// colour scaled by brightness, or black when lighting is off.
fn lighting_rgb(lighting: &Lighting) -> (u8, u8, u8) {
    if !lighting.enabled {
        return (0, 0, 0);
    }
    let (r, g, b) = parse_hex(&lighting.color);
    let scale =
        |c: u8| u8::try_from(u16::from(c) * u16::from(lighting.brightness) / 100).unwrap_or(c);
    (scale(r), scale(g), scale(b))
}

// ---------------------------------------------------------------------------
// Async, awaitable variants used by the IPC server (the GUI routes "apply now"
// / "read" device commands through the agent, which awaits and reports the
// result). Writes reuse the capture session's open channel when it targets the
// same device, exactly like the fire-and-forget `*_in_background` helpers, so
// the daemon never opens a second channel to a device it already holds.
// ---------------------------------------------------------------------------

/// Apply `dpi` to `route`, reusing the capture session's channel when possible.
pub async fn apply_dpi(
    capture: &CaptureChannel,
    route: &DeviceRoute,
    dpi: u32,
) -> Result<(), WriteError> {
    let dpi = u16::try_from(dpi).unwrap_or(u16::MAX);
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
