// The code a run executes, for `run.json`: the package name and version, and the commit of the code
// with its working-tree state. A run bundle usually lies outside the AutoSim checkout, so the
// repository of the bundle directory says nothing about the code; the commit is read from the
// package root of the running module (`dist/` or `src/`). An installed package (under a
// `node_modules` directory, in a project or a global prefix) has no commit of its own: a repository
// around a `node_modules` directory is the user's project, so no commit is read for such a root.

import { execFileSync } from "node:child_process";

import { isInstalledPackage, packageInfo, packageRoot } from "../util/pythonPlane.js";

export { packageRoot };

interface RepositoryState {
  /** Top level of the repository. */
  repository: string;
  /** `HEAD` commit; null when the repository has no commit. */
  sha: string | null;
  /** `git status --porcelain` (tracked and untracked files outside `.gitignore`); "" when clean. */
  status: string | null;
  /** Whether `status` lists any file; null when the status could not be read. */
  dirty: boolean | null;
}

interface CodeGitRecord {
  /** Commit and working-tree state of the code that runs (the package root of this module). */
  sha: string | null;
  status: string | null;
  dirty: boolean | null;
  /** The package root the commit was read from. */
  root: string;
  /** Top level of its repository; null when the package root is not in a repository (an export) or
   *  is an installed package under `node_modules`. */
  repository: string | null;
}

function git(cwd: string, args: string[]): string | null {
  try {
    return execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return null;
  }
}

/** State of the repository that contains `dir`; null when `dir` is in none. */
export function repositoryState(dir: string): RepositoryState | null {
  const repository = git(dir, ["rev-parse", "--show-toplevel"]);
  if (!repository) return null;
  const status = git(repository, ["status", "--porcelain"]);
  return {
    repository,
    sha: git(repository, ["rev-parse", "--verify", "HEAD"]) || null,
    status,
    dirty: status === null ? null : status.length > 0,
  };
}

/** `run.json` fields: `git` for the code that runs and, when the bundle directory lies in a
 *  repository, `bundleGit` for that repository. */
/** The repository state of the code at `codeRoot`; null for an installed package. */
function codeRepositoryState(codeRoot: string): RepositoryState | null {
  return isInstalledPackage(codeRoot) ? null : repositoryState(codeRoot);
}

export function runGitFields(bundleDir: string, codeRoot: string = packageRoot()): {
  package: { name: string; version: string }; git: CodeGitRecord; bundleGit?: RepositoryState;
} {
  const code = codeRepositoryState(codeRoot);
  const bundle = repositoryState(bundleDir);
  return {
    package: packageInfo(),
    git: {
      sha: code?.sha ?? null,
      status: code?.status ?? null,
      dirty: code?.dirty ?? null,
      root: codeRoot,
      repository: code?.repository ?? null,
    },
    ...(bundle ? { bundleGit: bundle } : {}),
  };
}
