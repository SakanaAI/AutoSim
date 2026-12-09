import { createHash } from "node:crypto";

import { z } from "zod";

const CAPABILITY_SCHEMA = "autosim.simulator-capability/v1" as const;
const CAPABILITY_INSTANCE_SCHEMA = "autosim.capability-instance/v1" as const;
export const CAPABILITY_BUNDLE_SCHEMA = "autosim.capability-bundle/v1" as const;
const MAX_CAPABILITY_FILES = 64;
const MAX_CAPABILITY_BYTES = 4 * 1024 * 1024;

const Sha256 = z.string().regex(/^[0-9a-f]{64}$/);
const SymbolName = z.string().regex(/^[A-Za-z_][A-Za-z0-9_]*$/);

export function isSafeCapabilityPath(value: string): boolean {
  if (!value || value.startsWith("/") || value.includes("\\") || value.includes("\0")) return false;
  const parts = value.split("/");
  return parts.every((part) => part.length > 0 && part !== "." && part !== "..");
}

const CapabilityPath = z.string().refine(isSafeCapabilityPath, "unsafe capability path");

const DenseTensorPort = z.object({
  name: z.string().min(1),
  kind: z.literal("dense_tensor"),
  axes: z.array(z.string().min(1)).min(1),
  dtype: z.enum(["float32", "float64", "int32", "int64", "bool"]),
  suppliedBy: z.enum(["framework", "instance"]).default("framework"),
  causal: z.boolean().default(true),
  semantic: z.string().default(""),
  units: z.string().default(""),
}).strict();

const NumberParameter = z.object({
  type: z.literal("number"),
  minimum: z.number().finite().optional(),
  maximum: z.number().finite().optional(),
  default: z.number().finite().optional(),
  mutableBy: z.enum(["agent", "fit", "framework"]).default("agent"),
}).strict();

const IntegerParameter = z.object({
  type: z.literal("integer"),
  minimum: z.number().int().optional(),
  maximum: z.number().int().optional(),
  default: z.number().int().optional(),
  mutableBy: z.enum(["agent", "fit", "framework"]).default("agent"),
}).strict();

const BooleanParameter = z.object({
  type: z.literal("boolean"),
  default: z.boolean().optional(),
  mutableBy: z.enum(["agent", "fit", "framework"]).default("agent"),
}).strict();

const StringParameter = z.object({
  type: z.literal("string"),
  default: z.string().optional(),
  mutableBy: z.enum(["agent", "fit", "framework"]).default("agent"),
}).strict();

const EnumParameter = z.object({
  type: z.literal("enum"),
  values: z.array(z.string()).min(1).refine((xs) => new Set(xs).size === xs.length, "duplicate enum value"),
  default: z.string().optional(),
  mutableBy: z.enum(["agent", "fit", "framework"]).default("agent"),
}).strict();

const CapabilityParameterSpec = z.discriminatedUnion("type", [
  NumberParameter,
  IntegerParameter,
  BooleanParameter,
  StringParameter,
  EnumParameter,
]);
export type CapabilityParameterSpec = z.infer<typeof CapabilityParameterSpec>;

export const CapabilityManifest = z.object({
  schema: z.literal(CAPABILITY_SCHEMA),
  id: z.string().regex(/^[a-z0-9][a-z0-9._-]*$/),
  runtime: z.object({
    language: z.string().min(1),
    entrypoint: CapabilityPath,
    rollout: SymbolName.default("rollout"),
    fit: SymbolName.nullable().default(null),
    configure: SymbolName.nullable().default(null),
    projectLockSha256: Sha256.nullable().default(null),
  }).strict(),
  ports: z.object({
    inputs: z.array(DenseTensorPort),
    outputs: z.array(DenseTensorPort).min(1),
  }).strict(),
  parameters: z.record(z.string().min(1), CapabilityParameterSpec).default({}),
  sourceFiles: z.array(CapabilityPath).min(1).max(MAX_CAPABILITY_FILES)
    .refine((xs) => new Set(xs).size === xs.length, "duplicate source file"),
  resources: z.object({
    maxWallSeconds: z.number().int().positive().max(86_400),
    maxCpuSeconds: z.number().int().positive().max(86_400),
  }).strict(),
  provenance: z.object({
    origin: z.enum(["manual_bootstrap", "agent_authored", "agent_forked", "retrieved"]),
    source: z.string().default(""),
    parentCapabilityHash: Sha256.nullable().default(null),
  }).strict(),
}).strict().superRefine((manifest, ctx) => {
  if (!manifest.sourceFiles.includes(manifest.runtime.entrypoint)) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["runtime", "entrypoint"],
      message: "entrypoint must be listed in sourceFiles",
    });
  }
  for (const [name, spec] of Object.entries(manifest.parameters)) {
    if (
      (spec.type === "number" || spec.type === "integer")
      && spec.minimum !== undefined
      && spec.maximum !== undefined
      && spec.minimum > spec.maximum
    ) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["parameters", name],
        message: "minimum exceeds maximum",
      });
    }
    if (spec.type === "enum" && spec.default !== undefined && !spec.values.includes(spec.default)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["parameters", name, "default"],
        message: "enum default is not one of values",
      });
    }
  }
});
export type CapabilityManifest = z.infer<typeof CapabilityManifest>;

const PortBinding = z.object({
  source: z.string().min(1),
  fields: z.array(z.string().min(1)).default([]),
}).strict();

export const CapabilityInstance = z.object({
  schema: z.literal(CAPABILITY_INSTANCE_SCHEMA),
  bindings: z.record(z.string().min(1), PortBinding).default({}),
  parameters: z.record(z.string().min(1), z.unknown()).default({}),
}).strict();
export type CapabilityInstance = z.infer<typeof CapabilityInstance>;

const PackedCapabilityFile = z.object({
  path: CapabilityPath,
  encoding: z.literal("base64"),
  content: z.string(),
  bytes: z.number().int().nonnegative(),
  sha256: Sha256,
}).strict();
export type PackedCapabilityFile = z.infer<typeof PackedCapabilityFile>;

export const PackedCapabilityBundle = z.object({
  schema: z.literal(CAPABILITY_BUNDLE_SCHEMA),
  manifest: CapabilityManifest,
  instance: CapabilityInstance,
  files: z.array(PackedCapabilityFile).min(1).max(MAX_CAPABILITY_FILES),
  definitionCanonical: z.string().min(1),
  instanceCanonical: z.string().min(1),
  capabilityHash: Sha256,
  instanceHash: Sha256,
}).strict();
export type PackedCapabilityBundle = z.infer<typeof PackedCapabilityBundle>;

/** How many capability definitions one iteration may be shown. Stated to the agent in the prompt and
 *  the skill chapter, so a capped shelf is never mistaken for a complete catalogue. */
export const CAPABILITY_SHELF_LIMIT = 8;

/** One shelf row: a materializable definition plus the evidence its prompt line reports.
 *
 *  Not a wire schema — the shelf is assembled KB-side and consumed by the prompt/agent surfaces. It
 *  lives here so the analysis layer can read a shelf without importing the KB store. */
export interface CapabilityShelfEntry {
  bundle: PackedCapabilityBundle;
  /** Dataset of the earliest admitted simulation that used this definition; null if none has. */
  originDatasetId: string | null;
  /** Admitted simulations that implement OR import this definition. 0 = never used since admission. */
  useCount: number;
  /** `createdAt` of the newest such simulation; null when nothing uses it. */
  lastUsedAt: string | null;
  /** When the definition itself entered the KB. */
  createdAt: string;
}

function normalizedJson(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(normalizedJson);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([key, item]) => [key, normalizedJson(item)]),
    );
  }
  return value;
}

function canonicalCapabilityJson(value: unknown): string {
  return JSON.stringify(normalizedJson(value));
}

function sha256CapabilityBytes(value: Buffer | string): string {
  return createHash("sha256").update(value).digest("hex");
}

function validateParameter(name: string, spec: CapabilityParameterSpec, value: unknown): unknown {
  if (spec.type === "number") {
    if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`${name} must be finite number`);
    if (spec.minimum !== undefined && value < spec.minimum) throw new Error(`${name} is below minimum`);
    if (spec.maximum !== undefined && value > spec.maximum) throw new Error(`${name} is above maximum`);
    return value;
  }
  if (spec.type === "integer") {
    if (typeof value !== "number" || !Number.isInteger(value)) throw new Error(`${name} must be integer`);
    if (spec.minimum !== undefined && value < spec.minimum) throw new Error(`${name} is below minimum`);
    if (spec.maximum !== undefined && value > spec.maximum) throw new Error(`${name} is above maximum`);
    return value;
  }
  if (spec.type === "boolean") {
    if (typeof value !== "boolean") throw new Error(`${name} must be boolean`);
    return value;
  }
  if (spec.type === "string") {
    if (typeof value !== "string") throw new Error(`${name} must be string`);
    return value;
  }
  if (typeof value !== "string" || !spec.values.includes(value)) {
    throw new Error(`${name} must be one of ${spec.values.join(", ")}`);
  }
  return value;
}

function normalizeCapabilityInstance(
  manifest: CapabilityManifest,
  raw: CapabilityInstance,
): CapabilityInstance {
  const extra = Object.keys(raw.parameters).filter((name) => manifest.parameters[name] === undefined);
  if (extra.length) throw new Error(`undeclared capability parameters: ${extra.sort().join(", ")}`);

  const parameters: Record<string, unknown> = {};
  for (const [name, spec] of Object.entries(manifest.parameters)) {
    const supplied = raw.parameters[name];
    if (supplied !== undefined) parameters[name] = validateParameter(name, spec, supplied);
    else if (spec.default !== undefined) parameters[name] = spec.default;
    else throw new Error(`missing capability parameter: ${name}`);
  }

  const instancePorts = manifest.ports.inputs.filter((port) => port.suppliedBy === "instance");
  const missingBindings = instancePorts.filter((port) => raw.bindings[port.name] === undefined);
  if (missingBindings.length) {
    throw new Error(`missing capability bindings: ${missingBindings.map((port) => port.name).join(", ")}`);
  }
  const portNames = new Set(manifest.ports.inputs.map((port) => port.name));
  const extraBindings = Object.keys(raw.bindings).filter((name) => !portNames.has(name));
  if (extraBindings.length) throw new Error(`bindings for undeclared ports: ${extraBindings.sort().join(", ")}`);

  return CapabilityInstance.parse({ ...raw, parameters });
}

export function packCapabilityBundle(
  rawManifest: unknown,
  rawInstance: unknown,
  sourceBytes: ReadonlyMap<string, Buffer>,
): PackedCapabilityBundle {
  const manifest = CapabilityManifest.parse(rawManifest);
  const instance = normalizeCapabilityInstance(manifest, CapabilityInstance.parse(rawInstance));
  if (sourceBytes.size !== manifest.sourceFiles.length) {
    throw new Error("source file set does not match manifest");
  }

  let totalBytes = 0;
  const files = manifest.sourceFiles.map((path) => {
    const content = sourceBytes.get(path);
    if (content === undefined) throw new Error(`missing capability source file: ${path}`);
    totalBytes += content.byteLength;
    return {
      path,
      encoding: "base64" as const,
      content: content.toString("base64"),
      bytes: content.byteLength,
      sha256: sha256CapabilityBytes(content),
    };
  });
  if (totalBytes > MAX_CAPABILITY_BYTES) {
    throw new Error(`capability source exceeds ${MAX_CAPABILITY_BYTES} bytes`);
  }
  const definitionCanonical = canonicalCapabilityJson({
    manifest,
    files: files.map(({ path, bytes, sha256 }) => ({ path, bytes, sha256 })),
  });
  const capabilityHash = sha256CapabilityBytes(definitionCanonical);
  const instanceCanonical = canonicalCapabilityJson({
    capabilityHash,
    instance,
  });
  const instanceHash = sha256CapabilityBytes(instanceCanonical);
  return PackedCapabilityBundle.parse({
    schema: CAPABILITY_BUNDLE_SCHEMA,
    manifest,
    instance,
    files,
    definitionCanonical,
    instanceCanonical,
    capabilityHash,
    instanceHash,
  });
}
