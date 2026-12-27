# Security

`deadsalmon replay` and `replay_audit` run a script that you give them, 21 times by default. **Treat a script from someone else, or from an AI agent, as
untrusted.** The `audit` function runs your own code inside your own Python, without any isolation.

## What the sandbox does, and what it does not

`replay` starts scripts in `sandbox-exec` on macOS or bubblewrap on Linux. This limits accidents and simple misuse:

- The script has no network, and can only write to its own temporary folder.
- Of your own environment variables, it only gets `PATH`, `HOME` and `LANG`.

It is not strong protection:

- **The script can still read every file that you can read.**
- It can use as much memory and processor time as it likes until the timeout.
- **Nobody has reviewed the sandbox for security.** The tests only try a few direct ways to write elsewhere or reach the network.
- `--no-sandbox` and `sandbox=False` switch it off.

For a script that you have reason to distrust, use a container or a virtual machine without a network and without your files.

## Report a problem

Please do not open a public issue. Use [a private report on GitHub](https://github.com/BANTURAKESH/deadsalmon/security/advisories/new), which only the maintainer can
see. Say which version and system you use, and how to repeat the problem.
One person maintains this project, so an answer can take a while.
