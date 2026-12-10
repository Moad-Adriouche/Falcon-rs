// FALCON desktop GUI, v0.0.1.
// Thin entry point: all setup lives in the library so the Tauri code
// stays in one place and the app can be tested without a window.
fn main() {
    falcon_gui::run();
}
