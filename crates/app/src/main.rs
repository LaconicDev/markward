mod app;
mod camera;
mod cli;
mod input;

use std::process::ExitCode;

use winit::event_loop::{ControlFlow, EventLoop};

use crate::app::App;

fn main() -> ExitCode {
    let options = match cli::parse_args(std::env::args()) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{}", cli::usage());
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("Error: {err}\n\n{}", cli::usage());
            return ExitCode::FAILURE;
        }
    };

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new(&options);
    event_loop.run_app(&mut app).expect("event loop failed");
    ExitCode::SUCCESS
}
