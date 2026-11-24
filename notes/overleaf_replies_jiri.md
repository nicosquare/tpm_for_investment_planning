# Replies to Jiří's Overleaf comments (proofreading, 22 Nov 2026)

Post after the Section III push, so each reply points to text visible on Overleaf; then resolve the thread.

## Ready to post (Section III, pushed 9f4e739)

- **Maximum** ("Because the objective minimizes investment cost rather than maximizing likelihood…"):
  Agreed. The reason is now the ratio (7): in log space it is a difference of two circuit outputs, so a one-sided bound would err in the unsafe direction for one of them, and the maximum must hold exactly (III-C, Maximum approximation).

- **SOS2 vs segment selection** ("Which variant is used?"):
  We use SOS2. The segment-selection formulation is removed. The paragraph now spells out SOS2 (special ordered set of type 2), describes the interpolation in words, and gives the knot placement and the size per sum node: d binaries for the maximum and d+1 SOS2 sets, so refining the curves adds no binaries but the search branches on the knots (Table IV).

- **"Native"** ("I'd prefer it was introduced somewhere"):
  Defined in III-B as you suggested: the exact evaluation by the fitted SPN, as opposed to its MILP encoding.

## Ready to post after the next sync (Section IV, Encoding accuracy)

- **Fixed binaries and constraints in Table IV** ("how are the piece-wise encoding do more segments without adding binary vars?", "If SOS2 are used, this writing might be misleading"):
  Each curve is one SOS2 set. Extra knots only add continuous weights to that set, which enter a fixed number of linear
  constraints (sum to one, interpolate the argument, interpolate the value), and the solver enforces adjacency by branching
  on the set, so binaries and linear constraints stay constant while the variables grow. The segment-selection description
  is no longer in Section III. The paragraph after Table IV now says this explicitly; we did not add an SOS2 column because
  the number of sets is the same for every PWL row.

## Pending (Introduction, reply after the paragraph is final)

- **Němeček et al. paragraph** (his rewrite before the contributions): kept his five differences. Changes to mention:
  - an opening sentence stating our approach;
  - the first point adds the one-sided vs exact maximum (his "denominator fixed / different issue");
  - the fourth point says we *refine* the max approximation, since the PWL is built on it.

  The paragraph is purple and still under review (length).
