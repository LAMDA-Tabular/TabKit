"""Built-in table estimators, native architectures and their published sizes.

Class names refer to exports of the family package. Only resolving a model
imports its package and creates its task-specific inference preset.
"""

from dataclasses import dataclass, field

from .._imports import lazy_exports


@dataclass(frozen=True)
class AttentionSite:
    """Visibility contract for an attention implementation supplied by a family."""

    name: str
    axis: str
    keys: str
    query_to_query: bool

    @classmethod
    def context_rows(cls, name):
        return cls(name, axis="rows", keys="context_rows", query_to_query=False)


@dataclass(frozen=True)
class Variant:
    """Defaults bind both the architecture and its preset unless the latter takes other keywords."""

    name: str
    estimator: str
    aliases: tuple[str, ...] = ()
    defaults: dict = field(default_factory=dict)
    preset_kwargs: dict | None = None


@dataclass(frozen=True, kw_only=True)
class Architecture:
    module: str
    prefix: str
    tasks: tuple[str, ...] = ("classification", "regression")
    inference_module: str | None = None
    context_kind: str
    managed_cache: bool = True
    attention_site: AttentionSite | None = None
    variants: tuple[Variant, ...]

    @property
    def backbone(self):
        return f"{self.prefix}Backbone"

    @property
    def config(self):
        return f"{self.prefix}Config"

    @property
    def classification(self):
        return f"{self.prefix}ForTabClassification" if "classification" in self.tasks else None

    @property
    def regression(self):
        return f"{self.prefix}ForTabRegression" if "regression" in self.tasks else None

    @classmethod
    def standard(cls, module, prefix, name, *, aliases=(), preset_kwargs=None, **options):
        """Declare a single variant with conventional backbone and estimator names."""
        variant = Variant(name, f"{prefix}Model", aliases=aliases, preset_kwargs=preset_kwargs)
        return cls(
            module=module,
            prefix=prefix,
            variants=(variant,),
            **options,
        )

    def exports(self):
        """Only the configuration and the implemented network classes are public."""
        return {
            self.config: f".configuration_{self.module}",
            **{
                name: f".modeling_{self.module}"
                for name in (self.backbone, self.classification, self.regression)
                if name is not None
            },
        }

    def aliases_for(self, variant):
        return ((self.module,) if variant is self.variants[0] else ()) + variant.aliases


# The first variant supplies the architecture name's defaults and aliases.
ARCHITECTURES = (
    Architecture.standard(
        "tabsil_v1_5", "TabSilV15", "TabSil-1.5",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabsil_v1_5.icl.rows"),
        aliases=("TabSil 1.5",),
    ),
    Architecture.standard(
        "causilo_v1_5", "CausiloV15", "Causilo-1.5",
        inference_module="_causilo_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("causilo_v1_5.icl.rows"),
        preset_kwargs={"version": "1.5"},
    ),
    Architecture.standard(
        "causilo", "Causilo", "Causilo",
        inference_module="_causilo_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("causilo.icl.rows"),
        preset_kwargs={"version": "1.0"},
    ),
    Architecture.standard(
        "tababax", "TabAbax", "TabAbax",
        context_kind="kv",
    ),
    Architecture.standard(
        "tabh2o", "TabH2O", "TabH2O",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabh2o.icl.rows"),
    ),
    Architecture.standard(
        "lightpfn_v2", "LightPFNV2", "LightPFN-2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lightpfn_v2.icl.rows"),
        aliases=("LightPFN-2.0.1",),
    ),
    Architecture.standard(
        "lightpfn", "LightPFN", "LightPFN",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lightpfn.icl.rows"),
    ),
    Architecture.standard(
        "sap_rpt_oss", "SAPRPTOSS", "SAP-RPT-OSS",
        context_kind="repr",
    ),
    Architecture(
        module="nori",
        prefix="Nori",
        tasks=("regression",),
        context_kind="kv",
        variants=(
            Variant("Nori", "NoriModel", defaults={"size": "6m"}),
            Variant(
                "Nori-30M",
                "Nori30MModel",
                defaults={"size": "30m"},
            ),
        ),
    ),
    Architecture.standard(
        "ftfm", "FTFM", "FTFM",
        tasks=("classification",),
        context_kind="kv",
        attention_site=AttentionSite.context_rows("ftfm.icl.rows"),
    ),
    Architecture.standard(
        "tabldm", "TabLDM", "Xiaomi-TabLDM",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabldm.icl.rows"),
    ),
    Architecture.standard(
        "exaone_tabular", "EXAONETabular", "EXAONE-Tabular",
        context_kind="kv",
        attention_site=AttentionSite(
            "exaone_tabular.icl.rows",
            axis="rows",
            keys="context_rows_and_summaries",
            query_to_query=False,
        ),
    ),
    Architecture.standard(
        "exaone_tabular_v1_5", "EXAONETabularV15", "EXAONE-Tabular-1.5",
        context_kind="repr",
        attention_site=AttentionSite.context_rows("exaone_tabular_v1_5.icl.rows"),
    ),
    Architecture.standard(
        "orionmsp", "OrionMSP", "OrionMSP",
        tasks=("classification",),
        context_kind="repr",
    ),
    Architecture.standard(
        "tabswift", "TabSwift", "TabSwift",
        context_kind="kv",
        attention_site=AttentionSite(
            "tabswift.icl.rows",
            axis="rows",
            keys="context_rows_and_registers",
            query_to_query=False,
        ),
    ),
    Architecture.standard(
        "tabfm", "TabFM", "TabFM",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabfm.icl.rows"),
    ),
    Architecture.standard(
        "inpriora", "Inpriora", "Inpriora",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("inpriora.icl.rows"),
    ),
    Architecture.standard(
        "firepfn", "FirePFN", "FirePFN",
        context_kind="repr",
        aliases=("LUHAI/FirePFN",),
        attention_site=AttentionSite.context_rows("firepfn.icl.rows"),
    ),
    Architecture.standard(
        "refineicl_v2", "RefineICLV2", "RefineICLV2",
        context_kind="kv",
        aliases=(
            "RefineICL-2", "LingSante-Pulse-RefineICL-2",
            "inclusionAI/LingSante-Pulse-RefineICL-2",
        ),
        attention_site=AttentionSite(
            "refineicl_v2.icl.rows",
            axis="rows",
            keys="context_rows_and_registers",
            query_to_query=False,
        ),
    ),
    Architecture(
        module="kumo",
        prefix="Kumo",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("kumo.icl.rows"),
        variants=(
            Variant(
                "Kumo-Tabular-Small",
                "KumoSmallModel",
                aliases=("Kumo-Small",),
                defaults={"size": "small"},
            ),
            Variant(
                "Kumo-Tabular-Medium",
                "KumoMediumModel",
                aliases=("Kumo-Medium",),
                defaults={"size": "medium"},
            ),
            Variant(
                "Kumo-Tabular",
                "KumoTabularModel",
                aliases=("Kumo-Large", "Kumo-Tabular-Large"),
                defaults={"size": "large"},
            ),
        ),
    ),
    Architecture(
        module="seldon",
        prefix="Seldon",
        context_kind="context_states",
        attention_site=AttentionSite.context_rows("seldon.icl.rows"),
        variants=(
            Variant(
                "Seldon",
                "SeldonModel",
                defaults={"size": "seldon"},
            ),
            Variant(
                "Seldon-Mini",
                "SeldonMiniModel",
                defaults={"size": "seldon-mini"},
            ),
        ),
    ),
    Architecture.standard(
        "tabpfn_v2_5", "TabPFNV25", "RealTabPFN-2.5",
        inference_module="tabpfn_v2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v2_5.column.rows"),
        preset_kwargs={"version": "v2.5"},
    ),
    Architecture.standard(
        "tabpfn_v2_6", "TabPFNV26", "TabPFN-2.6",
        inference_module="tabpfn_v2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v2_6.column.rows"),
        preset_kwargs={"version": "v2.6"},
    ),
    Architecture.standard(
        "tabpfn_v2", "TabPFNV2", "TabPFNv2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v2.column.rows"),
        preset_kwargs={"version": "v2"},
    ),
    Architecture.standard(
        "tabicl", "TabICL", "TabICL",
        tasks=("classification",),
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabicl.icl.rows"),
    ),
    Architecture.standard(
        "tabicl_v2", "TabICLV2", "TabICLv2",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabicl_v2.icl.rows"),
    ),
    Architecture.standard(
        "tabpfn_v3", "TabPFNV3", "TabPFN-3",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v3.icl.rows"),
    ),
    Architecture(
        module="tabpfn_v3_5",
        prefix="TabPFNV35",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabpfn_v3_5.icl.rows"),
        variants=(
            Variant(
                "TabPFN-3.5",
                "TabPFNV35Model",
                defaults={"size": "standard"},
            ),
            Variant(
                "TabPFN-3.5-Fast",
                "TabPFNV35FastModel",
                defaults={"size": "fast"},
            ),
        ),
    ),
    Architecture(
        module="lattice",
        prefix="Lattice",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lattice.icl.rows"),
        variants=(
            Variant(
                "Lattice",
                "LatticeModel",
                defaults={"size": "default"},
            ),
            Variant(
                "Lattice-tiny",
                "LatticeTinyModel",
                defaults={"size": "tiny"},
            ),
        ),
    ),
    Architecture(
        module="lattice_v1_1",
        prefix="LatticeV11",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("lattice_v1_1.icl.rows"),
        variants=(
            Variant(
                "Lattice-1.1-Small",
                "LatticeV11Model",
                aliases=("Lattice-1.1",),
                defaults={"size": "small"},
            ),
            Variant("Lattice-1.1-Tiny", "LatticeV11TinyModel", defaults={"size": "tiny"}),
        ),
    ),
    Architecture.standard(
        "limix_v2", "LimiXV2", "LimiX-2-1016",
        aliases=("LimiX-2",),
        context_kind="kv",
    ),
    Architecture.standard(
        "tabdpt", "TabDPT", "TabDPT",
        inference_module="_tabdpt_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabdpt.icl.rows"),
        preset_kwargs={"version": "1.1"},
    ),
    Architecture.standard(
        "tabdpt_turbo", "TabDPTTurbo", "TabDPT-Turbo",
        inference_module="_tabdpt_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabdpt_turbo.icl.rows"),
        preset_kwargs={"version": "1.2"},
    ),
    Architecture.standard(
        "tabdpt_v1_3", "TabDPTV13", "TabDPT-1.3",
        inference_module="_tabdpt_shared",
        context_kind="kv",
        attention_site=AttentionSite.context_rows("tabdpt_v1_3.icl.rows"),
        preset_kwargs={"version": "1.3"},
    ),
)

# Build lazy lookup tables without importing the family implementations.
ESTIMATORS = {}
BY_MODEL_TYPE = {}
BY_NAME = {}
EXPORTS = {}
for family in ARCHITECTURES:
    if family.module in BY_MODEL_TYPE:
        raise ValueError(f"Duplicate model architecture {family.module!r}")
    BY_MODEL_TYPE[family.module] = family
    for variant in family.variants:
        if variant.name in ESTIMATORS:
            raise ValueError(f"Duplicate catalog name {variant.name!r}")
        BY_NAME[variant.name] = (family, variant)
        ESTIMATORS[variant.name] = f"{family.module}.estimator:{variant.estimator}"
    for cls in family.exports():
        if EXPORTS.setdefault(cls, family.module) != family.module:
            raise ValueError(f"Conflicting model export {cls!r}")


def family_exports(namespace):
    """Expose the registered names without importing configuration or network code."""
    module = namespace["__name__"].rsplit(".", 1)[-1]
    return lazy_exports(namespace, BY_MODEL_TYPE[module].exports())


# User-registered families are also discoverable without importing the Auto factories.
EXTRA_NATIVE = {}
