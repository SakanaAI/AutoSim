# Security Policy

## Reporting a Vulnerability

Please report security issues privately rather than opening a public GitHub issue:

- **GitHub Security Advisories:** Open a private report at <https://github.com/SakanaAI/AutoSim/security/advisories/new>.
- **Contact form:** If you cannot use GitHub Security Advisories, reach the maintainers through the [AutoSim contact form](https://docs.google.com/forms/d/e/1FAIpQLSf7ZDfvOMcC9dS-QXYpv9DTA8qeGrtswziTUQYJvyiR_8l6iA/viewform).

Include steps to reproduce, the affected version (`autosim --version`), and any relevant sandbox or environment details (`autosim doctor`).

## Threat Model and Sandbox Scope

AutoSim executes LLM-generated candidate simulation code and invokes external coding agents with approval prompts disabled.

- **Candidate isolation:** On Linux with working `bubblewrap` (`bwrap`), candidate simulators run with no network access, a read-only filesystem, and empty mounts over declared dataset and application directories. On macOS, Python candidates run under an in-process CPython audit guard without kernel filesystem or network isolation, and Julia candidates are refused.
- **Agent isolation:** On Linux with working `bubblewrap`, the coding agent keeps provider network access while declared application roots, `AUTOSIM_SANDBOX_HIDE`, scratch caches, and run state are hidden. On macOS, the coding agent runs with your account permissions.
- **Untrusted inputs:** Do not run searches on sensitive data without Linux `bubblewrap` isolation or an isolated container/VM. See [docs/sandbox.md](docs/sandbox.md) for the exact boundaries.
