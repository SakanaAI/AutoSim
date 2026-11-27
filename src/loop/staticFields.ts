// Static-field delivery. A dataset that declares time-independent spatial context
// (`ProblemSpec.static_field_names`, for example acoustic material maps) delivers it to every
// candidate rollout as the fifth argument `static_fields`; a dataset without a declaration keeps the
// four-argument contract. Static fields are inputs, never scored channels.

/** Whether candidate rollouts on this dataset receive its declared static fields. */
export function deliversStaticFields(dataset: { staticFieldNames?: readonly string[] | null }): boolean {
  return (dataset.staticFieldNames?.length ?? 0) > 0;
}
