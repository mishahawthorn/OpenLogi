//! HID++ `0x2121 HiResWheel` writes.

use std::sync::Arc;

use hidpp::{
    channel::HidppChannel,
    device::Device,
    feature::CreatableFeature,
    feature::hires_wheel::{HiResWheelFeature, WheelEventTarget, WheelResolution},
};
use tracing::debug;

use crate::route::DeviceRoute;
use crate::write::{SharedChannel, WriteError, open_feature, with_route};

/// Write the device's native vertical-scroll inversion flag.
///
/// HID++ `0x2121` applies this flag while wheel movement is reported through
/// native HID, so the OS still receives ordinary scroll events but the direction
/// has already been transformed by the mouse firmware. That preserves true
/// per-device semantics even when several mice share one receiver.
///
/// Returns [`WriteError::FeatureUnsupported`] when the device lacks `0x2121` or
/// reports that native inversion is not supported.
pub async fn set_scroll_inversion(
    route: &DeviceRoute,
    inverted: bool,
    force: bool,
) -> Result<(), WriteError> {
    let index = route.device_index();
    with_route(route, move |channel| async move {
        set_scroll_inversion_on_channel(&channel, index, inverted, force).await
    })
    .await
}

async fn set_scroll_inversion_on_channel(
    channel: &Arc<HidppChannel>,
    index: u8,
    inverted: bool,
    force: bool,
) -> Result<(), WriteError> {
    let mut device = Device::new(Arc::clone(channel), index)
        .await
        .map_err(|_| WriteError::DeviceUnreachable { index })?;
    let feature = open_feature::<HiResWheelFeature>(&mut device).await?;
    let capabilities = feature
        .get_wheel_capabilities()
        .await
        .map_err(|e| WriteError::Hidpp(format!("{e:?}")))?;
    if !capabilities.has_invert {
        return Err(WriteError::FeatureUnsupported {
            feature_hex: HiResWheelFeature::ID,
        });
    }
    let mode = feature
        .get_wheel_mode()
        .await
        .map_err(|e| WriteError::Hidpp(format!("{e:?}")))?;
    // Idempotent fast path: the desired state is "native HID reporting with this
    // invert flag". When the wheel already reports it, skip the write — config
    // reloads fire on every DPI / SmartShift / binding change, and re-writing the
    // wheel mode each time is needless HID++ traffic that can race other writes.
    //
    // `force` bypasses this: the wheel controller can latch into a corrupt state
    // (scroll reversed + hi-res "fast") that still *reports* the configured
    // invert flag, so the read-back matches and the skip would leave it stuck —
    // only a physical power-cycle otherwise clears it. The reapply-on-wake path
    // forces the write to self-heal that within a nap cycle.
    if !force && mode.inverted == inverted && mode.target == WheelEventTarget::Native {
        debug!(
            index,
            inverted, "native scroll inversion already set; skipping"
        );
        return Ok(());
    }
    // On the healing path, pin resolution to Low too: a corruption also flips the
    // wheel to hi-res (the "fast" scrolling), and preserving `mode.resolution`
    // would carry that corruption forward. Low is the native-ratchet default a
    // power-cycle restores. The idempotent path preserves whatever's there.
    let resolution = if force {
        WheelResolution::Low
    } else {
        mode.resolution
    };
    let written = feature
        .set_wheel_mode(WheelEventTarget::Native, resolution, inverted)
        .await
        .map_err(|e| WriteError::Hidpp(format!("{e:?}")))?;
    debug!(
        index,
        inverted,
        resolution = ?written.resolution,
        target = ?written.target,
        "wrote native scroll inversion"
    );
    Ok(())
}

/// Write native scroll inversion on an already-open [`SharedChannel`].
pub async fn set_scroll_inversion_on(
    shared: &SharedChannel,
    inverted: bool,
    force: bool,
) -> Result<(), WriteError> {
    set_scroll_inversion_on_channel(shared.channel(), shared.device_index(), inverted, force).await
}

/// The device's current `0x2121` wheel mode, read back from hardware.
///
/// Used by the agent's volatile-settings audit to detect drift — a device
/// that silently reset its wheel to the firmware default (non-inverted,
/// hi-res, native) after a HID++ nap or reconnect while the software still
/// believes the configured state is in effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrollState {
    /// Native vertical-scroll inversion flag.
    pub inverted: bool,
    /// `true` when the wheel reports hi-res increments (the "fast" scrolling).
    pub hi_res: bool,
    /// `true` when wheel movement is reported through native HID (not diverted
    /// to HID++ events).
    pub native_target: bool,
}

async fn get_scroll_state_on_channel(
    channel: &Arc<HidppChannel>,
    index: u8,
) -> Result<ScrollState, WriteError> {
    let mut device = Device::new(Arc::clone(channel), index)
        .await
        .map_err(|_| WriteError::DeviceUnreachable { index })?;
    let feature = open_feature::<HiResWheelFeature>(&mut device).await?;
    let mode = feature
        .get_wheel_mode()
        .await
        .map_err(|e| WriteError::Hidpp(format!("{e:?}")))?;
    Ok(ScrollState {
        inverted: mode.inverted,
        hi_res: mode.resolution == WheelResolution::High,
        native_target: mode.target == WheelEventTarget::Native,
    })
}

/// Read the current `0x2121` wheel mode from `route`.
pub async fn get_scroll_state(route: &DeviceRoute) -> Result<ScrollState, WriteError> {
    let index = route.device_index();
    with_route(route, move |channel| async move {
        get_scroll_state_on_channel(&channel, index).await
    })
    .await
}

/// Read the current `0x2121` wheel mode on an already-open [`SharedChannel`].
pub async fn get_scroll_state_on(shared: &SharedChannel) -> Result<ScrollState, WriteError> {
    get_scroll_state_on_channel(shared.channel(), shared.device_index()).await
}

async fn heal_scroll_state_on_channel(
    channel: &Arc<HidppChannel>,
    index: u8,
    inverted: bool,
) -> Result<(), WriteError> {
    let mut device = Device::new(Arc::clone(channel), index)
        .await
        .map_err(|_| WriteError::DeviceUnreachable { index })?;
    let feature = open_feature::<HiResWheelFeature>(&mut device).await?;
    // Deliberately skip the get-capabilities / get-mode round trips that
    // `set_scroll_inversion` does: the drift audit already read the mode back
    // (so we know 0x2121 exists and what it holds), and during the flaky spell
    // that triggers a heal the device is slow — a 4-round-trip write blows the
    // timeout while this 2-round-trip one (feature-open + set) lands, the same
    // way single-write DPI/SmartShift reapplies get through. Pin Native + Low +
    // the configured invert: the corrupt state is non-inverted + hi-res.
    let written = feature
        .set_wheel_mode(WheelEventTarget::Native, WheelResolution::Low, inverted)
        .await
        .map_err(|e| WriteError::Hidpp(format!("{e:?}")))?;
    debug!(
        index,
        inverted,
        resolution = ?written.resolution,
        target = ?written.target,
        "healed wheel mode"
    );
    Ok(())
}

/// Force the wheel to Native + Low + `inverted` in a single write, skipping the
/// capability/mode pre-reads [`set_scroll_inversion`] performs. For the drift
/// self-heal path, where the state has already been read back and the device is
/// slow enough that the heavier write times out. Reuses an open capture channel.
pub async fn heal_scroll_state_on(
    shared: &SharedChannel,
    inverted: bool,
) -> Result<(), WriteError> {
    heal_scroll_state_on_channel(shared.channel(), shared.device_index(), inverted).await
}

/// [`heal_scroll_state_on`] against a `route` (opens a transient channel).
pub async fn heal_scroll_state(route: &DeviceRoute, inverted: bool) -> Result<(), WriteError> {
    let index = route.device_index();
    with_route(route, move |channel| async move {
        heal_scroll_state_on_channel(&channel, index, inverted).await
    })
    .await
}
