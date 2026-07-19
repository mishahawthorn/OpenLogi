//! Serializes HID++ transactions per physical device.
//!
//! A HID++ "transaction" is a request/response exchange, and several of them
//! chained together form one logical operation — resolving a feature index off
//! the root feature table and then calling into that feature, for example.
//!
//! Overlapping those exchanges against one device corrupts them. Two root
//! `getFeature` lookups in flight at once (say `0x1b04` for the capture
//! session's control table and `0x2121` for a wheel read) come back with each
//! other's feature index: the reply headers are indistinguishable — same device
//! index, same feature index `0`, same function — so nothing downstream can tell
//! the answers apart. Rotating the software ID does not help, because the
//! mismatch is in which *answer* the device produces, not in how replies are
//! paired to requests. Observed on an MX Master 3: the capture session armed
//! against `0x2121`'s index instead of `0x1b04`'s, read a 15-entry garbage
//! control table, found no gesture control in it, and left the gesture button
//! undiverted until something happened to re-arm it.
//!
//! The lock is keyed by device rather than by channel because the device is the
//! contention point — a transient channel opened for a write and the capture
//! session's long-lived channel reach the same hardware.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use tokio::sync::Mutex as AsyncMutex;

use crate::route::DeviceRoute;

/// Per-device locks, created on first use and kept for the process lifetime.
/// There is one entry per device the process has ever talked to, so the map
/// stays tiny — bounded by the number of paired devices, not by traffic.
static DEVICE_LOCKS: LazyLock<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The transaction lock for `route`'s device.
///
/// Callers `lock()` it around a whole multi-step HID++ operation, not around
/// each individual request — the corruption comes from interleaving the steps.
pub(crate) fn for_route(route: &DeviceRoute) -> Arc<AsyncMutex<()>> {
    // `DeviceRoute`'s Debug rendering is a faithful, distinct identity for each
    // route variant, which is all the key needs to be.
    let key = format!("{route:?}");
    let mut locks = DEVICE_LOCKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(locks.entry(key).or_default())
}

#[cfg(test)]
mod tests {
    use super::for_route;
    use crate::route::DeviceRoute;

    fn bolt(slot: u8) -> DeviceRoute {
        DeviceRoute::Bolt {
            receiver_uid: "AA00".to_string(),
            slot,
        }
    }

    #[test]
    fn the_same_device_shares_one_lock() {
        assert!(Arc::ptr_eq(&for_route(&bolt(1)), &for_route(&bolt(1))));
    }

    #[test]
    fn distinct_devices_do_not_block_each_other() {
        assert!(!Arc::ptr_eq(&for_route(&bolt(1)), &for_route(&bolt(2))));
    }

    use std::sync::Arc;
}
