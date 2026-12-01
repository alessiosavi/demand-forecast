"""Typed, corpus and upstream panels through one random-generator-driven interface."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from demand_forecast.data.episode import Item, Panel
from demand_forecast.data.episode.schema import MAX_CONTEXT, MAX_HORIZON
from demand_forecast.synthetic.typed import (
    GeneratedPanel,
    PanelRecipe,
    generate_typed_panel,
    sample_recipe,
    shuffle_assignment,
)

from .config import SourceConfig
from .corpus import CorpusIndex, RowCache, read_values


class PanelSource(Protocol):
    def panel(self, rng: np.random.Generator) -> tuple[Panel, dict]: ...


def apply_control(generated: GeneratedPanel, config: SourceConfig) -> Panel:
    """Return the exposed panel, with input controls addressed by the recipe seed.

    Shuffle includes nuisance twins and moves each hierarchy pair together once.
    ``None`` and ``missing_as_zero`` leave the exposed panel unchanged; the
    sampler fills missing target history after choosing the episode's anchor.
    No draws are taken from the source's caller-owned random generator.
    """
    if config.control == "shuffle":
        if len(generated.panel.items) < 2:
            raise ValueError("control='shuffle' requires at least two items")
        controlled = generated
        for record in generated.inputs:
            mechanism = record.twin if record.mechanism == "nuisance" else record.mechanism
            if mechanism not in generated.recipe.mechanisms or record.name in controlled.shuffled:
                continue
            if config.control_inputs == "attribute" and record.where != "static":
                continue
            if config.control_inputs == "column" and record.where != "dynamic":
                continue
            controlled = shuffle_assignment(controlled, record.name, seed=generated.recipe.seed)
        return controlled.panel
    if config.control == "no_dates":
        return replace(generated.panel, epoch=None)
    return generated.panel


class TypedSource:
    """Generate typed panels with optional input controls.

    ``shuffle`` requires ``max_items >= 2``; sampled recipes are clamped to
    between two items and that cap without drawing from the caller's generator.
    Both hierarchy attributes move together in one ``shuffle_assignment`` call;
    each hierarchy nuisance twin pair likewise moves together exactly once.
    This applies to both ``control_inputs='all'`` and ``'attribute'``.
    """

    def __init__(self, config: SourceConfig):
        if config.control == "shuffle" and config.max_items < 2:
            raise ValueError("control='shuffle' requires max_items >= 2")
        self.config = config

    def panel(self, rng: np.random.Generator) -> tuple[Panel, dict]:
        config = self.config
        seed = int(rng.integers(0, 2**63))
        if config.recipes:
            mechanisms = config.recipes[int(rng.integers(len(config.recipes)))]
            recipe = PanelRecipe(
                mechanisms=mechanisms,
                n_items=config.max_items,
                length=config.length,
                freq=config.freq or "D",
                n_nuisance=config.n_nuisance,
                nuisance_from=config.nuisance_from,
                singleton_share=config.singleton_share,
                heldout=config.heldout,
                complete_inputs=False,
                seed=seed,
            )
        else:
            recipe = sample_recipe(seed, heldout=config.heldout)
            n_items = min(recipe.n_items, config.max_items)
            if config.control == "shuffle":
                n_items = max(2, n_items)
            recipe = replace(recipe, n_items=n_items)
        generated = generate_typed_panel(recipe)
        return apply_control(generated, config), {
            "source": "typed",
            "generated": generated,
            "recipe": recipe,
            "control": config.control,
            "index": {item.item_id: i for i, item in enumerate(generated.panel.items)},
        }


class CorpusSource:
    def __init__(self, config: SourceConfig, root: Path | None = None):
        location = config.root if config.root is not None else root
        if location is None:
            raise ValueError("corpus source requires a root")
        self.config = config
        self.index = CorpusIndex.build(Path(location))
        if not self.index.rows:
            raise ValueError(f"corpus has no admitted rows: {location}")
        self.cache = RowCache()

    def panel(self, rng: np.random.Generator) -> tuple[Panel, dict]:
        row = self.index.pick(rng, self.config.folder_power)
        values = read_values(self.index, row, self.cache)
        targets, covariates = values["targets"], values["covariates"]
        designated = int(rng.integers(len(targets)))
        others = np.delete(np.arange(len(targets)), designated)
        selected = [designated, *rng.choice(others, min(15, len(others)), replace=False)]
        columns = rng.choice(len(covariates), min(32, len(covariates)), replace=False)
        roles = {f"cov_{i:03d}": str(rng.choice(("known", "past"))) for i in columns}
        item = Item(
            item_id=f"{values['file']}:{values['row']}",
            start=0,
            targets={f"target_{i:03d}": targets[i] for i in selected},
            dynamic={f"cov_{i:03d}": covariates[i] for i in columns},
            static={},
        )
        panel = Panel("corpus", (item,), roles, values["freq"], None, False)
        return panel, {
            "source": "corpus",
            "folder": values["file"].rsplit("/", 1)[0],
            "file": values["file"],
            "row": values["row"],
            "target": f"target_{designated:03d}",
        }


class UpstreamSource:
    """One undated upstream series per panel, optionally without covariates.

    One caller seed drives local CPU streams. Importing sources or constructing
    a mix never imports Simons.
    """

    def __init__(self, config: SourceConfig):
        self.config = config
        self._family_probabilities = None
        if config.families:
            weights = np.array([weight for _, weight in config.families], dtype=np.float64)
            # Scale first so a sum of finite weights cannot overflow.
            weights /= weights.max()
            self._family_probabilities = weights / weights.sum()

    def panel(self, rng: np.random.Generator) -> tuple[Panel, dict]:
        try:
            from simons.synth import generate
            from simons.synth.covariates.effects import synthetic
        except ModuleNotFoundError as error:
            if error.name == "simons" or (error.name or "").startswith("simons."):
                raise ImportError(
                    "UpstreamSource requires the pinned Simons source: clone the revision in "
                    "third_party/simons/PINNED and put <checkout>/src on PYTHONPATH, "
                    "or generate a guest job with --upstream."
                ) from error
            raise
        import torch

        seed = int(rng.integers(0, 2**63))
        local = np.random.default_rng(seed)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        record = {"source": "upstream", "seed": seed, "target": "target_000"}
        generation_options = {}
        if self._family_probabilities is not None:
            # Use a child stream so selection leaves the effects and role draws alone.
            family_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
            index = family_rng.choice(len(self.config.families), p=self._family_probabilities)
            family = self.config.families[index][0]
            generation_options["families"] = (family,)
            record["family"] = family
        # Effects normalize the history: upstream padding can otherwise hide
        # all of it while leaving observations only in the future segment.
        base = generate(
            1, MAX_CONTEXT + MAX_HORIZON, generator, "cpu", **generation_options, pad=0.0
        ).numpy()
        share = self.config.plain_share
        if share > 0 and local.random() < share:
            target, covariates = base[0], []
        else:
            target, covariates = synthetic(
                SimpleNamespace(uni=[(base[0], None)]), local, MAX_CONTEXT, MAX_HORIZON
            )
        dynamic = {f"cov_{i:03d}": values.astype(np.float64) for i, values in enumerate(covariates)}
        roles = {name: str(local.choice(("known", "past"))) for name in dynamic}
        item = Item(
            item_id=f"upstream:{seed}",
            start=0,
            targets={"target_000": target.astype(np.float64)},
            dynamic=dynamic,
            static={},
        )
        return Panel("upstream", (item,), roles, None, None, False), record


class SourceMix:
    def __init__(self, sources, *, corpus_root: Path | None = None):
        configs = tuple(sources)
        weights = np.array([source.weight for source in configs], dtype=np.float64)
        if (
            not len(weights)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or not weights.sum() > 0
        ):
            raise ValueError("source weights must be finite, nonnegative and have a positive sum")
        self._weights = weights / weights.sum()
        self.sources: tuple[PanelSource, ...] = tuple(
            self._source(config, corpus_root) for config in configs
        )

    @staticmethod
    def _source(config: SourceConfig, corpus_root: Path | None) -> PanelSource:
        if config.kind == "typed":
            return TypedSource(config)
        if config.kind == "corpus":
            return CorpusSource(config, root=corpus_root)
        return UpstreamSource(config)

    @property
    def corpus_digest(self) -> str | None:
        digests = [
            source.index.digest for source in self.sources if isinstance(source, CorpusSource)
        ]
        if not digests:
            return None
        if len(set(digests)) == 1:
            return digests[0]
        return listing_digest_for_sources(digests)

    def panel(self, rng: np.random.Generator) -> tuple[Panel, dict]:
        return self.sources[int(rng.choice(len(self.sources), p=self._weights))].panel(rng)


def listing_digest_for_sources(digests: list[str]) -> str:
    from .corpus import listing_digest

    return listing_digest((str(i), 0, digest) for i, digest in enumerate(digests))
