//! Starting the game (from a terminal, or a self-test) must not cover the windows the user is working in. Windows puts
//! a new window on top even when it does not take the focus, so the window is sent under the others the moment it is
//! made: an observer on its raw handle, which bevy_winit adds right after creating it, calls SetWindowPos(HWND_BOTTOM)
//! on the main thread. Anything later leaves it on top for ~200 ms while bevy starts up (measured: a PreStartup or
//! PreUpdate system, WindowLevel::AlwaysOnBottom, or the same call from another thread, which waits for the busy main
//! thread); a hidden or off-screen window gets no frames at all. It stays an ordinary window: clicking it or its
//! taskbar button brings it forward as usual.
use bevy::prelude::*;
use bevy::window::{PrimaryWindow, RawHandleWrapper};

/// When the primary window gets its raw handle (it was just made), sends it under the other windows.
pub fn on_window_made(add: On<Add, RawHandleWrapper>, q: Query<&RawHandleWrapper, With<PrimaryWindow>>) {
    let Ok(handle) = q.get(add.entity) else { return };
    #[cfg(windows)]
    if let raw_window_handle::RawWindowHandle::Win32(h) = handle.get_window_handle() {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SetWindowPos(hwnd: isize, after: isize, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        }
        const HWND_BOTTOM: isize = 1;
        const SWP_NOSIZE: u32 = 0x1;
        const SWP_NOMOVE: u32 = 0x2;
        const SWP_NOACTIVATE: u32 = 0x10;
        // SAFETY: the handle is this app's live window, on its own (main) thread; the call changes only its z-order,
        // without activating it.
        unsafe { SetWindowPos(h.hwnd.get(), HWND_BOTTOM, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE) };
    }
    #[cfg(not(windows))]
    let _ = handle;
}
