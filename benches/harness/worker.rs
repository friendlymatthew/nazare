use anyhow::{Context, Result, ensure};
use std::{
    env,
    ffi::OsStr,
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdout, Command, Stdio},
    time::Duration,
};

pub struct Worker {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Worker {
    pub fn sample(&mut self, iterations: u64) -> Duration {
        let nanos = self.request(&iterations.to_string()).unwrap();
        Duration::from_nanos(nanos.parse().unwrap())
    }

    fn start(command: &mut Command) -> Result<Self> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("starting {command:?}"))?;

        Ok(Self {
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        })
    }

    pub fn duckdb(suite: &str, source: impl AsRef<OsStr>) -> Result<Self> {
        let mut cmd = if let Some(python) = env::var_os("NAZARE_PYTHON") {
            Command::new(python)
        } else if Command::new("python3")
            .args(["-c", "import _duckdb; exit(_duckdb.__version__ != '2.0.1')"])
            .output()
            .is_ok_and(|r| r.status.success())
        {
            Command::new("python3")
        } else {
            let mut uv = Command::new("uv");
            uv.args(["run", "--with", "duckdb==2.0.1", "python3"]);
            uv
        };

        Self::start(cmd.args(["benches/duckdb_worker.py", suite]).arg(source))
    }

    #[allow(dead_code)] // Only ClickBench verifies inside the worker.
    pub fn verify(&mut self, q: u32, sql: &str, rows: &[Vec<impl ToString>]) -> Result<()> {
        let rows = rows
            .iter()
            .map(|row| row.iter().map(ToString::to_string).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let reply = self.request(&serde_json::to_string(&(q, sql, rows))?)?;

        ensure!(reply == "ok", "DuckDB verification failed: {reply}");

        Ok(())
    }

    pub fn request(&mut self, message: &str) -> Result<String> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{message}")?;
        let mut line = String::new();

        ensure!(
            self.output.read_line(&mut line)? > 0,
            "DuckDB worker exited unexpectedly"
        );

        Ok(line.trim().to_owned())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}
