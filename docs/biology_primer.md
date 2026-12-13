# Biology primer (just enough for this project)

**Cell, nucleus, DNA.** The nucleus holds the DNA. When a drug damages DNA or stops cell
division, the nucleus changes: it can shrink, fragment, or become larger and brighter.
The **DAPI** stain shows it.

**Cytoskeleton.** The cell's internal scaffolding. Two parts are stained here:
- **Microtubules** (made of tubulin): long fibres that also pull chromosomes apart during
  division. Drugs that *stabilise* them (e.g. taxol) or *destabilise* them freeze division
  in characteristic shapes.
- **Actin filaments**: shape the cell edge and let it move. Actin-disrupting drugs make
  cells round up or collapse.

**Mechanism of action (MoA).** *How* a drug acts, at the level of its target: "inhibits
protein synthesis", "damages DNA", "inhibits a kinase". Compounds with the same MoA tend to
cause similar changes in cell appearance; that is the signal the model looks for.

**Concentration (dose).** The same compound at a higher dose usually gives a stronger version
of the same effect. Very low doses may show no effect at all, which is one reason not all
compound-concentrations have a label.

**DMSO control.** DMSO is the solvent the drugs are dissolved in. Wells with DMSO only show
"untreated" cells. Because they carry no drug effect, they are ideal for measuring and
removing nuisance variation (plate, staining, microscope).

**Batch effect.** Plates imaged on different days differ slightly in staining and
illumination. A model can learn these differences instead of biology. Batch correction
and the NSCB protocol guard against that.

**Phenotypic drug discovery.** Start from what a compound *does to cells* (the phenotype)
rather than from a known target. Image-based profiling makes this scalable: image many
compounds, compare their profiles, and infer MoA for unknown ones by similarity.
