//! The CLI may still have files to write after printing a progress report.
//! A reader that stopped early (e.g. head) should only discard the text.
use std::fmt;
use std::io::{self, Write};

fn send(mut writer: impl Write, args: fmt::Arguments<'_>) -> io::Result<()> {
    match writer.write_fmt(args).and_then(|()| writer.flush()) {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

pub(crate) fn emit(args: fmt::Arguments<'_>) {
    if let Err(error) = send(io::stdout().lock(), args) {
        super::fail(format!("stdout: {error}"));
    }
}

// Override only stdout macros in this CLI crate. Keep stderr diagnostics separate.
macro_rules! print {
    ($($arg:tt)*) => { $crate::output::emit(format_args!($($arg)*)) };
}

macro_rules! println {
    () => { $crate::output::emit(format_args!("\n")) };
    ($($arg:tt)*) => { $crate::output::emit(format_args!("{}\n", format_args!($($arg)*))) };
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FailOnFlush(io::ErrorKind);
    impl Write for FailOnFlush {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(self.0.into())
        }
    }

    #[test]
    fn only_a_closed_pipe_is_ignored_on_flush() {
        send(
            FailOnFlush(io::ErrorKind::BrokenPipe),
            format_args!("report"),
        )
        .unwrap();
        let err = send(
            FailOnFlush(io::ErrorKind::PermissionDenied),
            format_args!("report"),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }
}
