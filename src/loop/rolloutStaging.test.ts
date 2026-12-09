import { describe, it, expect } from "vitest";
import { existsSync, mkdtempSync, readdirSync, writeFileSync, utimesSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";

import {
  REJECTED_ROLLOUT_RETENTION,
  REJECTED_SUBDIR,
  resolveStagedRollout,
  retainRejectedRollout,
  stagedRolloutPath,
  stagedSimulationId,
} from "./rolloutStaging.js";

describe("staged rollout naming", () => {
  it("gives two claimants of one simulation id distinct paths", () => {
    const a = stagedRolloutPath("/r", "ds-s001", "3f1c9a20-1111-4111-8111-111111111111");
    const b = stagedRolloutPath("/r", "ds-s001", "8b7e4d55-2222-4222-8222-222222222222");
    expect(a).not.toBe(b);
    expect(stagedSimulationId(basename(a))).toBe("ds-s001");
    expect(stagedSimulationId(basename(b))).toBe("ds-s001");
  });

  it("recovers the simulation id from an attempt-keyed name", () => {
    // A dataset id may contain hyphens and underscores; only `@` separates the discriminator.
    expect(stagedSimulationId("tensor_ds-s022@3f1c9a20.npz")).toBe("tensor_ds-s022");
  });

  it("resolves an attempt-keyed bundle and a missing artifact", () => {
    const dir = mkdtempSync(join(tmpdir(), "stage-resolve-"));
    try {
      expect(resolveStagedRollout(dir, "ds-s001")).toBeNull();

      // Attempt-keyed, and NOT confusable with a different id sharing a prefix.
      const keyed = stagedRolloutPath(dir, "ds-s002", "3f1c9a20-1111-4111-8111-111111111111");
      writeFileSync(keyed, "keyed");
      writeFileSync(join(dir, "ds-s0021.npz"), "other id, longer");
      expect(resolveStagedRollout(dir, "ds-s002")).toBe(keyed);

      // Several attempt-keyed files for one id: the newest wins, deterministically.
      const older = stagedRolloutPath(dir, "ds-s003", "aaaaaaaa-1111-4111-8111-111111111111");
      const newer = stagedRolloutPath(dir, "ds-s003", "bbbbbbbb-2222-4222-8222-222222222222");
      writeFileSync(older, "older");
      writeFileSync(newer, "newer");
      utimesSync(older, new Date(1e9), new Date(1e9));
      utimesSync(newer, new Date(2e9), new Date(2e9));
      expect(resolveStagedRollout(dir, "ds-s003")).toBe(newer);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("returns null rather than throwing when the rollouts dir does not exist", () => {
    expect(resolveStagedRollout(join(tmpdir(), "no-such-rollouts-dir-4f21"), "ds-s001")).toBeNull();
  });
});

describe("rejected-rollout ring", () => {
  /** Stage a rejected artifact and retain it, stamping an explicit mtime so age is unambiguous. */
  const reject = (dir: string, simId: string, attempt: string, age: number, keep?: number) => {
    const staged = stagedRolloutPath(dir, simId, attempt);
    writeFileSync(staged, `npz-${attempt}`);
    const retained = retainRejectedRollout(dir, staged, simId.replace(/-s\d+$/, ""), keep);
    if (retained) {
      const path = join(dir, retained);
      utimesSync(path, new Date(age * 1000), new Date(age * 1000));
    }
    return retained;
  };
  const ring = (dir: string) => readdirSync(join(dir, REJECTED_SUBDIR)).sort();

  const withDir = (body: (dir: string) => void) => {
    const dir = mkdtempSync(join(tmpdir(), "reject-ring-"));
    try {
      body(dir);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  };

  it("keeps the K most recent rejections per dataset and evicts the oldest", () => {
    withDir((dir) => {
      const names: string[] = [];
      // Four rejections in a run, strictly increasing age stamps so "oldest" is well defined.
      for (let i = 0; i < 4; i++) {
        const attempt = `${i}${"a".repeat(7)}-1111-4111-8111-111111111111`;
        const retained = reject(dir, `ds-s001`, attempt, 1e9 + i, 3);
        expect(retained).toBe(`${REJECTED_SUBDIR}/${basename(stagedRolloutPath(dir, "ds-s001", attempt))}`);
        names.push(basename(retained!));
      }
      // K+1 staged ⇒ exactly K retained, and the evicted one is the FIRST, not an arbitrary file.
      expect(ring(dir)).toEqual(names.slice(1).sort());
      expect(existsSync(join(dir, REJECTED_SUBDIR, names[0]!))).toBe(false);
    });
  });

  it("rings each dataset independently, including id-prefix neighbours", () => {
    withDir((dir) => {
      // "ds" is a strict prefix of "ds2": a sloppy prefix match would let one dataset evict the
      // other's evidence. Three rejections each, K=2.
      for (let i = 0; i < 3; i++) {
        reject(dir, "ds-s001", `${i}aaaaaaa-1111-4111-8111-111111111111`, 1e9 + i, 2);
        reject(dir, "ds2-s001", `${i}bbbbbbb-2222-4222-8222-222222222222`, 1e9 + i, 2);
      }
      const kept = ring(dir);
      expect(kept.filter((f) => stagedSimulationId(f) === "ds-s001")).toHaveLength(2);
      expect(kept.filter((f) => stagedSimulationId(f) === "ds2-s001")).toHaveLength(2);
    });
  });

  it("never evicts an admitted artifact, and never serves a ringed one as an admitted rollout", () => {
    withDir((dir) => {
      // An admitted candidate's artifact stays in `rollouts/` itself and is left in place.
      const admitted = stagedRolloutPath(dir, "ds-s001", "ffffffff-9999-4999-8999-999999999999");
      writeFileSync(admitted, "admitted");
      // Rejections far beyond K, all claiming the SAME simulation id (the normal case: the id is
      // allocated from the admitted count, so it does not advance until something admits).
      for (let i = 0; i < 6; i++) {
        reject(dir, "ds-s001", `${i}ccccccc-3333-4333-8333-333333333333`, 1e9 + i, 3);
      }
      expect(existsSync(admitted)).toBe(true);
      expect(ring(dir)).toHaveLength(3);
      // The ring lives in its own namespace, so resolution for the shared id cannot reach it.
      expect(resolveStagedRollout(dir, "ds-s001")).toBe(admitted);
    });
  });

  it("unlinks instead of retaining when K is 0, and tolerates a missing artifact", () => {
    withDir((dir) => {
      const staged = stagedRolloutPath(dir, "ds-s001", "3f1c9a20-1111-4111-8111-111111111111");
      writeFileSync(staged, "npz");
      expect(retainRejectedRollout(dir, staged, "ds", 0)).toBeNull();
      expect(existsSync(staged)).toBe(false);
      expect(existsSync(join(dir, REJECTED_SUBDIR))).toBe(false); // no dir created for K=0

      // An eval that crashed before dumping leaves nothing to retain — not an error.
      const never = stagedRolloutPath(dir, "ds-s002", "8b7e4d55-2222-4222-8222-222222222222");
      expect(retainRejectedRollout(dir, never, "ds", 3)).toBeNull();
    });
  });

  it("defaults to a ring of three", () => {
    expect(REJECTED_ROLLOUT_RETENTION).toBe(3);
    withDir((dir) => {
      for (let i = 0; i < 5; i++) {
        reject(dir, "ds-s001", `${i}ddddddd-4444-4444-8444-444444444444`, 1e9 + i);
      }
      expect(ring(dir)).toHaveLength(REJECTED_ROLLOUT_RETENTION);
    });
  });
});
