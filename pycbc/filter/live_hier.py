# Copyright (C) 2026 Rahul Dhurkunde
#
# This program is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation; either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General
# Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
"""Hierarchical (three-stage) ratio/FIR matched filtering for PyCBC Live.

A drop-in replacement for LiveBatchMatchedFilter when the bank is a
hierarchical FIR bank written by pycbc_fir_bank. Each top-level reference
template is matched-filtered once per stride with an FFT (stage 1); real FIR
filters turn its output into the series of each mid-level reference (stage 2);
short complex FIR filters applied to those give every fine template's SNR,
searched with the gated peak search of the matchedfilter library (stage 3).

The filtering, trigger recording and signal-consistency code is that of
MatchedFilterRatioControl (pycbc_inspiral_fir). What differs is the lifetime of
the state: the offline code builds one tree and one search per top template per
job, while here every tree, leaf bank and gate calibration is built once and
reused for every stride.
"""

import collections
import ctypes
import gc
import heapq
import logging
import os
import re
import time

import numpy as np

from pycbc.events import ranking
from pycbc.filter.matched_filter_ratio import (
    MatchedFilterRatioControl,
    _mf_search,
    _mf_td,
)
from pycbc.filter.matchedfilter import get_cutoff_indices
from pycbc.vetoes.chain import SignalConsistencyChain
from pycbc.vetoes.chisq import SingleDetPowerChisq
from pycbc.vetoes.sgchisq import SingleDetSGChisq

logger = logging.getLogger(__name__)


# Calls (one per detector per stride with process_data) after a calibration
# in which release_planning_memory runs again
RELEASE_CALLS_AFTER_CALIBRATION = 4

# Fine templates (and their parents' spectra) are rebuilt on demand for the
# triggers a stride tests and kept per tree, with the chisq and sg veto caches
# that attach to each. A tree only drops them when it recalibrates, which is
# rare after the first strides, so over a long run they grow without bound
# (about 33 kB per template, some 60 new templates a stride per worker). When a
# worker holds more than this many, every tree's caches are cleared at the
# start of the next stride; rebuilding a template takes a fraction of a ms.
FINE_TEMPLATE_CACHE_LIMIT = int(os.environ.get("PYCBC_HIER_FINE_CACHE_LIMIT", "20000"))


def release_planning_memory(collect=True):
    """Free the caches the matchedfilter library fills while planning gates.

    Choosing a leaf group's gate chain simulates signal and noise records and
    keeps them in module-level caches (about 1 GB per process for sb135), which
    are only needed to plan again. Clearing them after a tree is calibrated
    costs a little planning time and keeps a worker near 1 GB, so that 63
    workers fit on one node. With ``collect`` False the cyclic garbage
    collection is skipped: a full collection takes about a second on a large
    worker, so a stride that recalibrates many trees clears the caches after
    each tree and collects once at the end. Returns the number of caches cleared.
    """
    cleared = 0
    for name in ("matchedfilter.gatechain", "matchedfilter._signal_law",
                 "matchedfilter.gatemodel", "matchedfilter._gatedraws"):
        try:
            module = __import__(name, fromlist=["_"])
        except ImportError:
            continue
        for key, value in vars(module).items():
            if re.fullmatch("_[A-Z_]+", key) and isinstance(value, dict) and value:
                value.clear()
                cleared += 1
    if collect:
        gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    return cleared


def disable_transparent_huge_pages():
    """Stop the kernel backing this process's memory with 2 MB huge pages.

    The stage-2 series buffers span the whole segment but each stride writes only the
    span it searches (about 20 s), and the rest stays as untouched, zero-filled pages
    that use no memory. With transparent huge pages set to "always" (as on sciama),
    each small write commits a whole 2 MB page instead, so most of every buffer row
    becomes resident: about twice the memory per sub-bank. Applies to memory touched
    from now on, in this process only. Returns True on success.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        return libc.prctl(41, 1, 0, 0, 0) == 0   # PR_SET_THP_DISABLE
    except (OSError, AttributeError):
        return False


# Leaf options tried in turn for a tree whose gates the library cannot plan. The gates
# need the expected signal power to spread over enough frequency bins of a leaf block;
# short, high-mass top templates concentrate it in a narrow band, which longer blocks
# resolve. The last resort searches without gates.
LEAF_FALLBACKS = ({}, {"fft_lengths": [4096]}, {"fft_lengths": [8192]}, {"engine": "flat"})


def _unplannable(err):
    """Whether a library error says the gates of a tree cannot be planned."""
    return "no localised correlation peak" in str(err)


class _Top:
    """The persistent state of one top-level reference template's tree."""

    def __init__(self, index):
        self.index = int(index)
        self.fallback = 0
        self.template = None
        self.band = None
        self.children = None
        self.groups = None
        self.parent_specs = {}
        self.fine_templates = {}
        self.search = None
        self.root = None
        # sigmasq of the top template in the PSD the gates were calibrated on
        self.calibration_sigmasq = None
        self.num_templates = 0


def _groups_by_top(bank):
    """{top index: level-1 group indices below it} for the active part of bank."""
    bank._ensure_open()
    active = {int(c) for c in bank.coarse_indices}

    def below(level, index):
        if level == 1:
            return [int(index)] if int(index) in active else []
        kids = bank.level_groups[level][str(int(index))]["fine_bank_index"][:]
        return [g for k in kids for g in below(level - 1, int(k))]

    return {int(t): below(bank.num_levels, int(t)) for t in bank.top_indices}


def split_groups(bank, n_workers, chunk_fraction=0.25, mode="pieces"):
    """Share the leaf groups of ``bank`` between workers, balancing the number
    of fine templates while keeping each top template on as few workers as
    possible.

    With ``mode="whole"``, trees are kept whole wherever they fit: a tree is
    cut only when it is larger than one worker's share, into the fewest
    pieces of about equal size, so no tree's stage-1 filter and top output
    are repeated on several workers unless it must be. The pieces (or whole
    trees) are then handed out as below. This balances well when the largest
    tree is small next to a worker's share (few workers per job); with many
    workers per job ``"pieces"`` balances better.

    Every worker filters the top templates above its groups (one FFT and its
    buffers each, per stride), so spreading every top over every worker
    multiplies that cost by the number of workers. Here a top whose templates
    fit in a quarter of a worker's share stays whole on one worker; a larger
    top is cut into pieces of about that size, in bank order. The pieces are
    then handed out largest first, each to the least loaded worker.

    Returns a list with one sorted array of level-1 group indices per worker.
    """
    if mode not in ("pieces", "whole"):
        raise ValueError("split mode must be 'pieces' or 'whole', not %r" % (mode,))
    counts = {}
    units = []
    total = 0
    for top, groups in _groups_by_top(bank).items():
        sizes = [bank.group_template_count(g, level=1) for g in groups]
        counts.update(zip(groups, sizes))
        total += sum(sizes)
        units.append((top, groups, sizes))
    share = total / max(1, n_workers)
    piece = max(1.0, chunk_fraction * share)
    pieces = []
    for top, groups, sizes in units:
        n_tree = sum(sizes)
        if mode == "whole":
            # the fewest pieces of about equal size that each fit a share
            k = max(1, int(np.ceil(n_tree / share - 1e-9)))
            target, cuts = n_tree / k, k - 1
        else:
            target, cuts = piece, len(groups)
        cur, cur_n = [], 0
        for g, n in zip(groups, sizes):
            cur.append(g)
            cur_n += n
            if cur_n >= target and cuts > 0:
                pieces.append((cur_n, top, cur))
                cur, cur_n = [], 0
                cuts -= 1
        if cur:
            pieces.append((cur_n, top, cur))
    shares = [[] for _ in range(n_workers)]
    loads = np.zeros(n_workers)
    for n, top, groups in sorted(pieces, key=lambda x: (-x[0], x[1])):
        w = int(np.argmin(loads))
        shares[w].extend(groups)
        loads[w] += n
    return [np.array(sorted(s), dtype=int) for s in shares]


def shard_groups(bank, shard, n_shards):
    """The level-1 group indices of one of ``n_shards`` parts of ``bank``,
    for running one bank as several pycbc_live jobs.

    Trees are kept whole: largest first, each goes to the part with the
    fewest fine templates so far, so the parts are about equal in templates
    and no tree's stage-1 filter runs in two jobs. Every tree is in exactly
    one part. Returns a sorted array of group indices.
    """
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} is not in 0..{n_shards - 1}")
    trees = []
    for top, groups in _groups_by_top(bank).items():
        n = sum(bank.group_template_count(g, level=1) for g in groups)
        trees.append((n, top, groups))
    loads = np.zeros(n_shards)
    mine = []
    for n, top, groups in sorted(trees, key=lambda x: (-x[0], x[1])):
        k = int(np.argmin(loads))
        loads[k] += n
        if k == shard:
            mine.extend(groups)
    return np.array(sorted(mine), dtype=int)


class LiveHierMatchedFilter(MatchedFilterRatioControl):
    """Calculate SNR and signal consistency tests with the hierarchical
    ratio filter for one MPI worker's share of a hierarchical FIR bank.

    Parameters
    ----------
    bank : pycbc.waveform.bank.RatioFilterBank
        The hierarchical FIR bank, opened at the filter segment's delta_f.
    param_table : pycbc.io.WaveformArray
        Template parameters of the fine bank (as in the live FilterBank), in
        file order; indexed by fine template id for the trigger output.
    top_indices : sequence of int
        The top-level reference templates to filter. Their leaf groups are
        those in ``bank.coarse_indices``; tops left without any are dropped.
    snr_threshold : float
        Minimum SNR to record a trigger.
    sample_rate : float
        Sample rate of the data, in Hz.
    chisq_bins : str or int
        Power chisq bins (0 disables the power chisq).
    sg_chisq : SingleDetSGChisq, optional
        Sine-Gaussian chisq, built on ``bank``.
    sgchisq_snr_threshold : float, optional
        Minimum SNR to calculate the sine-Gaussian chisq.
    false_dismissal : float
        Tolerated probability of the leaf gates missing a signal at the SNR
        threshold.
    peak_window : float
        Length in seconds of the bins the leaf search reports one peak per
        template in. The loudest peak per template per stride is kept.
    high_frequency_cutoff : float, optional
        High frequency cutoff in Hz (defaults to Nyquist).
    recalibrate_difference : float, optional
        Rebuild a tree's gate calibration when the sigmasq of its top
        template has moved by more than this fraction since calibration.
    release_planning_memory : bool, optional
        Free the library's gate-planning caches after each tree is
        calibrated (see ``release_planning_memory``). Default True.
    followup_window : float, optional
        Length in seconds of the follow-up window, as in the offline search
        (``--followup-num-bins`` x ``--followup-bin-width``): around every
        primary trigger in one detector, the same template is filtered again
        in each other detector over this window, centred on the primary,
        without the leaf gates. Its peaks are recorded as follow-up triggers
        (``is_followup``), whatever their SNR above
        ``followup_snr_threshold``. Requires ``process_data_multi``. Half the
        window must not exceed one stride: the part of a window after the
        newest data is filtered at the next stride. Default None (off).
    followup_bin_width : float
        Bin width in seconds of the follow-up window: one peak per bin.
    followup_keep_loudest : int, optional
        Keep only this many of the loudest follow-up peaks per window.
    followup_snr_threshold : float
        Minimum SNR of a follow-up peak. Default 0.
    max_inner_rows : int, optional
        Bound the mid-level series each tree's search holds at once: the
        library's ``HierarchicalSearch(max_inner_rows=...)``, which produces
        at most this many inner rows at a time, searches their leaves and
        reuses the rows (shared by all the trees of the worker). Default None:
        every mid-level series of a stride is held until its leaves are
        searched.
    share_plans : bool, optional
        Share the library's transform plans between the leaf plans
        (``matchedfilter.set_plan_sharing``): one plan per block length per
        worker instead of several per leaf plan. Default False.
    full_slots : int, optional
        Full-band template spectra each leaf plan holds (the library's leaf
        option ``full_slots``): the rest are made from the taps when a
        survivor of the gates is refined. Default None: all of them.
    series_group : int, optional
        Data blocks each leaf plan filters together and holds buffers for
        (the library's leaf option ``series_group``). Leaf groups are small, so
        these buffers can outweigh their templates. Default None: the
        library's choice.
    """

    def __init__(
        self,
        bank,
        param_table,
        top_indices,
        snr_threshold,
        sample_rate,
        chisq_bins=0,
        sg_chisq=None,
        sgchisq_snr_threshold=None,
        false_dismissal=1e-3,
        peak_window=1.0,
        high_frequency_cutoff=None,
        recalibrate_difference=0.2,
        release_planning_memory=True,
        snr_abort_threshold=None,
        newsnr_threshold=None,
        max_triggers_in_batch=None,
        followup_window=None,
        followup_bin_width=0.025,
        followup_keep_loudest=None,
        followup_snr_threshold=0.0,
        max_inner_rows=None,
        series_group=None,
        full_slots=None,
        share_plans=False,
    ):
        # The parent constructor needs offline segments; set what its
        # methods use directly instead.
        self.bank = bank
        self.param_table = param_table
        self.threshold = float(snr_threshold)
        self.delta_f = float(bank.delta_f)
        self.sample_rate = float(sample_rate)
        self.f_high = high_frequency_cutoff
        self.cluster_window_samples = max(1, round(peak_window * self.sample_rate))
        self.group_keep_loudest = None
        self.do_followup = False
        self.snr_abort_threshold = snr_abort_threshold
        self.newsnr_threshold = newsnr_threshold
        self.max_triggers_in_batch = max_triggers_in_batch
        self.recalibrate_difference = recalibrate_difference
        self.release_planning_memory = release_planning_memory
        self.max_inner_rows = max_inner_rows
        # Calls left in which to release the planning caches again after a
        # calibration: the leaf banks keep planning for a few calls after
        # their first run, which fills the caches again
        self._release_calls = 0
        self.instruments = []
        self._decimated_psds = {}
        self._fine_correlations = {}
        self._ref_blocks = {}
        self._batch = None
        self._triggers = {}
        self._followup = {}

        # Follow-up of primary triggers in the other detectors (offline's
        # _follow_up_secondaries, split across strides at the data edge)
        self.live_followup = bool(followup_window)
        self.followup_bins = max(1, round(followup_bin_width * self.sample_rate))
        self.followup_num_bins = (
            max(1, int(round(followup_window / followup_bin_width)))
            if self.live_followup
            else 0
        )
        self.followup_len = self.followup_bins * self.followup_num_bins
        # Offset of a window's start before the primary, as offline
        self.followup_half = (
            (self.followup_num_bins // 2) * self.followup_bins
            + self.followup_bins // 2
        )
        self.followup_window = self.followup_len / self.sample_rate
        self.followup_keep_loudest = followup_keep_loudest
        self.followup_threshold = float(followup_snr_threshold or 0.0)
        # Samples of every series computed before the stride: the windows
        # reach back followup_half, and a follow-up trigger's chisq reads up
        # to one leaf block (at most 4 s) around it.
        self.followup_back = (
            self.followup_half + self.followup_bins + int(4 * self.sample_rate)
            if self.live_followup
            else 0
        )
        self._pid = 0                 # primary trigger ids, never reused
        self._carry_pids = set()      # last stride's primaries with pending windows
        self._pending = collections.defaultdict(list)  # (top, leaf) -> windows
        self._new_pending = []
        self._t0 = {}                 # GPS time of sample 0 of each detector's segment

        exact_dec = float(bank.sample_rate) / self.sample_rate
        self.decimation = round(exact_dec)
        if abs(exact_dec - self.decimation) > 1e-5 or self.decimation < 1:
            raise ValueError(
                f"Bank sample rate ({bank.sample_rate} Hz) must be an integer "
                f"multiple of data sample rate ({self.sample_rate} Hz)."
            )
        self.leaf_options = {
            "tap_sample_rate": int(bank.sample_rate),
            "data_sample_rate": int(self.sample_rate),
            "false_dismissal": float(false_dismissal),
            "binsize": self.cluster_window_samples,
        }
        if series_group:
            self.leaf_options["series_group"] = int(series_group)
        if full_slots:
            self.leaf_options["full_slots"] = int(full_slots)
        if share_plans:
            import matchedfilter
            if hasattr(matchedfilter, "set_plan_sharing"):
                matchedfilter.set_plan_sharing(True)   # one filtering thread per worker

        # Signal consistency, as LiveBatchMatchedFilter: only the loudest
        # max_triggers_in_batch triggers of a stride are tested (see _thin),
        # with the power chisq, then the sine-Gaussian chisq for those passing
        # the newsnr cut. The cut itself is applied in _results, after the
        # loudest triggers are chosen, so 'skip' and not 'remove' here.
        power = SingleDetPowerChisq(chisq_bins, None)
        steps = []
        if power.do:
            steps.append("power")
            if newsnr_threshold:
                steps.append(f"newsnr:{newsnr_threshold}:lower:skip")
        if sg_chisq is not None and sg_chisq.do:
            if sgchisq_snr_threshold:
                steps.append(f"snr:{sgchisq_snr_threshold}:lower:skip")
            steps.append("sg")
        self.chain = SignalConsistencyChain(power, sg_chisq, steps=steps)
        self.veto_callback = self.chain.values if steps else None
        self.power_do = power.do
        self._loudest = {}
        self._npeaks = 0
        self._ntested = 0

        self.n_series = int(round(self.sample_rate / self.delta_f))
        self.tops = []
        for index in top_indices:
            top = _Top(index)
            self._build_tree(top)
            if top.groups:
                self.tops.append(top)
        logger.info(
            "Hierarchical filter: %d top templates, %d fine templates",
            len(self.tops),
            sum(t.num_templates for t in self.tops),
        )

    @classmethod
    def from_cli(cls, args, live_bank, worker, n_workers):
        """Build the worker's filter from the pycbc_live options."""
        from pycbc.waveform.bank import RatioFilterBank

        if not args.hier_keep_huge_pages:
            logger.info(
                "Transparent huge pages disabled for this worker: %s",
                disable_transparent_huge_pages(),
            )
        seglen = args.hier_segment_length
        delta_f = 1.0 / seglen
        flen = int(seglen * args.sample_rate) // 2 + 1
        lfc = None if args.enable_bank_start_frequency else args.low_frequency_cutoff
        bank = RatioFilterBank(
            args.bank_file,
            filter_length=flen,
            delta_f=delta_f,
            dtype=np.complex64,
            low_frequency_cutoff=lfc,
        )
        if len(bank.table) != len(live_bank.table):
            raise ValueError("The FIR bank and the live bank differ in length")
        # All tops, restricted to this worker's share of the leaf groups
        tops = [int(t) for t in bank.top_indices]
        shard = getattr(args, "hier_shard", None)
        if shard:
            k, n = (int(x) for x in shard.split("/"))
            bank.coarse_indices = shard_groups(bank, k, n)
            logger.info(
                "Bank shard %d/%d: %d leaf groups, %d fine templates",
                k, n, len(bank.coarse_indices),
                sum(bank.group_template_count(g, level=1) for g in bank.coarse_indices),
            )
        bank.coarse_indices = split_groups(
            bank, n_workers, mode=getattr(args, "hier_split", "pieces") or "pieces"
        )[worker]
        # The sine-Gaussian chisq looks templates up by hash, and the hashes
        # of the live bank's table are not those of the FIR bank
        sg_chisq = SingleDetSGChisq.from_cli(args, bank, args.chisq_bins)
        return cls(
            bank,
            live_bank.table,
            tops,
            args.snr_threshold,
            args.sample_rate,
            chisq_bins=args.chisq_bins,
            sg_chisq=sg_chisq,
            sgchisq_snr_threshold=args.sgchisq_snr_threshold,
            false_dismissal=args.hier_false_dismissal,
            peak_window=args.hier_peak_window,
            snr_abort_threshold=args.snr_abort_threshold,
            newsnr_threshold=args.newsnr_threshold,
            max_triggers_in_batch=args.max_triggers_in_batch,
            followup_window=args.hier_followup_window or None,
            followup_bin_width=args.hier_followup_bin_width,
            followup_keep_loudest=args.hier_followup_keep_loudest or None,
            followup_snr_threshold=args.hier_followup_snr_threshold,
            max_inner_rows=getattr(args, "hier_max_inner_rows", None) or None,
            series_group=getattr(args, "hier_series_group", None) or None,
            full_slots=getattr(args, "hier_full_slots", None) or None,
            share_plans=bool(getattr(args, "hier_share_plans", False)),
        )

    def _build_tree(self, top):
        """Read one top template and the FIR nodes below it."""
        top.children, top.groups = self.bank.build_children(top.index)
        top.num_templates = sum(len(g[0]) for g in top.groups.values())
        if not top.groups:
            return
        top.template = self.bank.get_coarse_template(top.index)
        kmin, kmax = get_cutoff_indices(
            top.template.f_lower, self.f_high, self.delta_f, self.n_series
        )
        top.template[:kmin] = 0
        top.template[kmax:] = 0
        top.band = (kmin, kmax)

    def _calibrate(self, top, ifo, psd):
        """Build the search of one tree, its gates calibrated on ``psd``.

        The expected signal power profile of the detector seen first is used
        for every detector: the leaf banks are then held once.
        """
        profile = (
            _mf_td.reference_profile(
                top.template,
                psd,
                float(top.template.f_lower or 0.0),
                float(self.f_high or 0.0),
                self.delta_f,
            ),
            self.delta_f,
        )
        top.root = _mf_search.Root(
            top.template,
            top.band,
            children=top.children,
            profile={ifo: profile},
            node_id=top.index,
        )
        top.search = _mf_search.HierarchicalSearch(
            [top.root],
            threshold=self.threshold,
            leaf_options=dict(self.leaf_options, **LEAF_FALLBACKS[top.fallback]),
            # The windows hook tells the search windows (extra 0) from the
            # spans the series must cover (extra = context) by this
            context=1 if self.live_followup else 0,
            # Only when set: library versions without the option still work
            **(
                {"max_inner_rows": int(self.max_inner_rows)}
                if self.max_inner_rows
                else {}
            ),
        )
        top.calibration_sigmasq = top.template.sigmasq(psd)
        top.parent_specs = {}
        top.fine_templates = {}

    def _first_run(self, top, ifo, psd, inputs):
        """Run a freshly calibrated tree, moving to the next leaf fallback (and
        dropping what the failed attempt recorded) while the library cannot plan
        its gates."""
        while True:
            saved = {
                c: {k: len(v) for k, v in trigs.items()}
                for c, trigs in self._triggers.items()
            }
            loudest = {c: list(h) for c, h in self._loudest.items()}
            counts = (self._npeaks, self._ntested)
            npending = len(self._new_pending)
            try:
                top.search.run(inputs, windows=self._windows, on_peaks=self._on_peaks)
                return
            except ValueError as err:
                if not _unplannable(err) or top.fallback + 1 >= len(LEAF_FALLBACKS):
                    raise
            for c, trigs in self._triggers.items():
                for k, v in trigs.items():
                    del v[saved.get(c, {}).get(k, 0):]
            self._loudest = loudest
            self._npeaks, self._ntested = counts
            del self._new_pending[npending:]
            top.fallback += 1
            logger.info(
                "Top template %d: gates cannot be planned with the default leaf "
                "blocks; using %s",
                top.index,
                LEAF_FALLBACKS[top.fallback],
            )
            self._calibrate(top, ifo, psd)
            self._select(top)

    def _select(self, top):
        """Point the inherited trigger code at one tree's state."""
        self.root = top.root
        self.search = top.search
        self.top_template = top.template
        self._groups = top.groups
        self.bank._groups = top.groups
        self.bank._parent_specs = top.parent_specs
        self.bank._fine_templates = top.fine_templates

    def process_data(self, data_reader):
        """Filter the newest stride of one detector's data with every
        template of this worker. Returns the trigger dict
        LiveBatchMatchedFilter returns, or False if the stride is aborted.
        """
        ifo = data_reader.detector
        return self.process_data_multi({ifo: data_reader})[ifo]

    def process_data_multi(self, data_readers):
        """Filter the newest stride of several detectors' data together: one
        search per top template over every detector, so that each primary
        trigger can be followed up in the other detectors.

        Parameters
        ----------
        data_readers : dict
            ``{ifo: StrainBuffer}``, each advanced to the stride and with a
            PSD.

        Returns
        -------
        dict
            ``{ifo: trigger dict or False}``, the trigger dicts as
            LiveBatchMatchedFilter returns them, with an ``is_followup``
            column when the follow-up is on; False where the stride is
            aborted.
        """
        tprep = time.perf_counter()
        # Sorted: the gates are calibrated on the first detector's PSD, the
        # same one on every worker
        ifos = sorted(data_readers)
        stildes, psds, spans = {}, {}, {}
        for ifo in ifos:
            reader = data_readers[ifo]
            stilde = reader.overwhitened_data(self.delta_f)
            nfull = (len(stilde) - 1) * 2
            valid_end = int(nfull - reader.trim_padding)
            valid_start = int(valid_end - reader.blocksize * reader.sample_rate)
            if valid_start < self.followup_back:
                raise ValueError(
                    "The filter segment is too short for the follow-up window: "
                    f"{valid_start} samples precede the stride, "
                    f"{self.followup_back} are needed"
                )
            # The live buffer hands out overwhitened data, which is what the
            # search takes as input; the tag is what the trigger code reads
            stilde.overwhitened = stilde
            stilde.analyze = slice(valid_start, valid_end)
            stilde.cumulative_index = valid_start
            stildes[ifo] = stilde
            psds[ifo] = stilde.psd
            spans[ifo] = (valid_start, valid_end)
            self._t0[ifo] = float(reader.start_time) - valid_start / self.sample_rate
        tprep = time.perf_counter() - tprep

        self.instruments = ifos
        self._spans = spans
        self._triggers = {ifo: collections.defaultdict(list) for ifo in ifos}
        self._followup = dict.fromkeys(ifos, 0)
        self._decimated_psds.clear()
        self._loudest = {ifo: [] for ifo in ifos}
        self._npeaks = self._ntested = 0
        self._new_pending = []
        veto_time = sum(self.chain.stage_times.values())
        dt = 1.0 / self.sample_rate
        t0 = time.perf_counter()
        any_calibrated = False
        if sum(len(t.fine_templates) for t in self.tops) > FINE_TEMPLATE_CACHE_LIMIT:
            # In place: the bank holds the selected tree's dicts too
            for t in self.tops:
                t.fine_templates.clear()
                t.parent_specs.clear()
        for top in self.tops:
            sigmasq = {ifo: top.template.sigmasq(psds[ifo]) for ifo in ifos}
            calibrated = False
            if top.search is None or (
                self.recalibrate_difference is not None
                and max(abs(s / top.calibration_sigmasq - 1) for s in sigmasq.values())
                > self.recalibrate_difference
            ):
                self._calibrate(top, ifos[0], psds[ifos[0]])
                calibrated = True
            self._select(top)
            self._current_top = top
            inputs = {}
            for ifo in ifos:
                scale = 2.0 * self.delta_f * dt / (
                    np.sqrt(sigmasq[ifo]) * self.decimation
                )
                # The series are computed from followup_back before the
                # stride (see _windows); peaks are searched in the stride.
                vs, ve = spans[ifo]
                inputs[ifo] = _mf_search.BlockInput(
                    [stildes[ifo]],
                    [(vs - self.followup_back, ve)],
                    lambda _root, _chunk, scale=scale: scale,
                    tags=[stildes[ifo]],
                )
            if calibrated:
                self._first_run(top, ifos[0], psds[ifos[0]], inputs)
            else:
                top.search.run(inputs, windows=self._windows, on_peaks=self._on_peaks)
            # The leaf banks plan their gates on their first run
            if calibrated and self.release_planning_memory:
                release_planning_memory(collect=False)
                any_calibrated = True
        # Release once more after each of the next few calls: about 1-2 GB
        # per worker that the planning would otherwise keep (measured on two
        # ET banks with no change in stride time)
        if any_calibrated:
            # One collection for every tree calibrated in this stride
            gc.collect()
            self._release_calls = RELEASE_CALLS_AFTER_CALIBRATION
        elif self._release_calls > 0 and self.release_planning_memory:
            self._release_calls -= 1
            release_planning_memory()
        self._fine_correlations.clear()
        self._ref_blocks.clear()
        self._batch = None
        logger.info(
            "%s hierarchical filter: data %.3f s, filter %.3f s (of which "
            "vetoes %.3f s), %d peaks, %d tested, %d follow-up windows",
            ",".join(ifos),
            tprep,
            time.perf_counter() - t0,
            sum(self.chain.stage_times.values()) - veto_time,
            self._npeaks,
            self._ntested,
            sum(self._followup.values()),
        )

        trigs = {
            ifo: {
                col: np.concatenate(arrs)
                for col, arrs in self._triggers[ifo].items()
                if arrs
            }
            for ifo in ifos
        }
        return self._results(trigs, data_readers, spans)

    def _windows(self, leaf, chunk, channel, extra):
        """The search's ``windows`` hook. Peaks are searched in the stride
        (``extra`` = 0); the series the leaves read, which the search computes
        over the windows widened by ``extra``, start followup_back samples
        before it, so that the follow-up windows can be filtered."""
        if not self.live_followup:
            return None
        vs, ve = self._spans[channel]
        if extra == 0:
            return [(vs, ve)]
        return [(vs - self.followup_back, ve)]

    def _on_peaks(self, ctx):
        """Record the peaks of one leaf group that can still be among the
        loudest of the stride, with their signal-consistency values; follow
        them up in the other detectors, and finish the follow-up windows the
        last stride left open for this leaf group."""
        self._fine_correlations.clear()
        self._ref_blocks.clear()
        top = self._current_top
        for ifo, res in ctx.peaks.items():
            res = self._thin(ctx, ifo, res)
            if res is None:
                continue
            ids_local, t_idxs = self._record_triggers(ctx, ifo, res)
            n = len(ids_local)
            if n == 0:
                continue
            pids = np.arange(self._pid, self._pid + n, dtype=np.int64)
            self._pid += n
            self._triggers[ifo]["pid"].append(pids)
            if self.live_followup:
                for other in ctx.channels:
                    if other != ifo:
                        self._follow_up(ctx, top, ifo, other, ids_local, t_idxs, pids)
        if self.live_followup:
            # Read, not popped: a leaf fallback in _first_run runs them again
            for ifo_b, local_id, a0, a1, pid in self._pending.get(
                (top.index, ctx.leaf.node_id), ()
            ):
                if ifo_b not in self._t0:
                    continue
                g = round(self._t0[ifo_b] * self.sample_rate)
                self._refilter(ctx, ifo_b, local_id, a0 - g, a1 - g, pid)

    def _follow_up(self, ctx, top, ifo_a, ifo_b, ids, t_idxs, pids):
        """Filter the follow-up windows of primaries in ifo_a in ifo_b, as
        offline (``_follow_up_secondaries``): a window of followup_num_bins
        bins starting followup_half samples before the primary. The bins up
        to the newest data are filtered now, the rest at the next stride."""
        bs, wlen = self.followup_bins, self.followup_len
        ve = self._spans[ifo_b][1]
        shift = round((self._t0[ifo_a] - self._t0[ifo_b]) * self.sample_rate)
        g = round(self._t0[ifo_b] * self.sample_rate)
        for local_id, t_a, pid in zip(ids, t_idxs, pids):
            start = shift + int(t_a) - self.followup_half
            stop = start + wlen
            now = start + max(0, min(wlen, (ve - start) // bs * bs))
            if now > start:
                self._refilter(ctx, ifo_b, int(local_id), start, now, int(pid))
            if stop > now:
                # In absolute samples: the next stride's segment starts later
                self._new_pending.append(
                    (
                        (top.index, ctx.leaf.node_id),
                        (ifo_b, int(local_id), g + now, g + stop, int(pid)),
                    )
                )

    def _refilter(self, ctx, ifo_b, local_id, start, stop, pid):
        """Filter one template of this leaf group over samples [start, stop)
        of ifo_b's series, without gates, and record the loudest peaks as
        follow-up triggers of primary ``pid``."""
        if ifo_b not in ctx.channels:
            return
        # A gap in the data can move a pending window off the series
        vs, ve = self._spans[ifo_b]
        lo = vs - self.followup_back
        bs = self.followup_bins
        if start < lo:
            start += -(-(lo - start) // bs) * bs
        stop = min(stop, ve)
        nbins = (stop - start) // bs
        if nbins < 1:
            return
        stop = start + nbins * bs
        self._followup[ifo_b] += 1
        res = ctx.refilter(
            ifo_b,
            windows=slice(start, stop),
            binsize=bs,
            threshold=self.followup_threshold,
            template_index=local_id,
        )
        if not res.snr.size:
            return
        keep = self.followup_keep_loudest
        if keep:
            # The window's share of followup_keep_loudest
            keep = max(1, -(-keep * nbins // self.followup_num_bins))
            if res.snr.size > keep:
                idx = np.sort(np.argpartition(np.abs(res.snr), -keep)[-keep:])
                res = type(res)(*(arr[idx] for arr in res))
        ids, _ = self._record_triggers(ctx, ifo_b, res, is_followup=True)
        if len(ids):
            self._triggers[ifo_b]["pid"].append(np.full(len(ids), pid, dtype=np.int64))

    def _thin(self, ctx, ifo, res):
        """Keep, of one leaf group's peaks, the loudest per template, and
        of those only the ones no quieter than the
        ``max_triggers_in_batch``-th loudest seen so far in this stride in
        this detector: no other peak can be in the stride's output. Returns
        None if none are left."""
        n = len(res.template_indices)
        self._npeaks += n
        if n == 0:
            return None
        snr = np.abs(res.snr)
        # Every peak found is kept, wherever its time lands once the
        # template's lag is taken off: the search covers the stride in the
        # parent series' samples, so a template with lag s is covered over
        # [start - s, end - s) each stride, and the strides tile its time
        # without a gap only if none of that is dropped.
        order = np.lexsort((-snr, res.template_indices))
        tids = res.template_indices[order]
        first = np.ones(len(order), dtype=bool)
        first[1:] = tids[1:] != tids[:-1]
        keep = order[first]
        nmax = self.max_triggers_in_batch
        if nmax:
            loudest = self._loudest.setdefault(ifo, [])
            if len(loudest) >= nmax:
                keep = keep[snr[keep] >= loudest[0]]
            for value in snr[keep]:
                if len(loudest) < nmax:
                    heapq.heappush(loudest, float(value))
                elif value > loudest[0]:
                    heapq.heapreplace(loudest, float(value))
        if len(keep) == 0:
            return None
        keep = np.sort(keep)
        self._ntested += len(keep)
        return type(res)(*(arr[keep] for arr in res))

    @staticmethod
    def _reduced_chisq(trigs, sel):
        """Reduced power chisq of the rows ``sel`` (0 where not computed)."""
        chisq = np.zeros(len(sel), dtype=np.float32)
        if len(sel) and "chisq" in trigs:
            dof = trigs["chisq_dof"][sel]
            done = dof > 0
            chisq[done] = trigs["chisq"][sel][done] / dof[done]
        return chisq

    def _results(self, trigs, data_readers, spans):
        """Reduce each detector's primary triggers to the loudest per fine
        template in the stride, cap and cut them as LiveBatchMatchedFilter
        does, keep the follow-up triggers of the primaries left, and format
        them as LiveBatchMatchedFilter does."""
        out, rows = {}, {}
        survivors = set()
        for ifo in data_readers:
            tr = trigs.get(ifo, {})
            n = len(tr.get("template_id", ()))
            fup = tr["is_followup"].astype(bool) if n else np.zeros(0, dtype=bool)
            prim = np.flatnonzero(~fup)
            if len(prim):
                # loudest per template
                snr_abs = np.abs(tr["snr"][prim])
                order = np.lexsort((-snr_abs, tr["template_id"][prim]))
                tids = tr["template_id"][prim][order]
                first = np.ones(len(order), dtype=bool)
                first[1:] = tids[1:] != tids[:-1]
                sel = prim[order[first]]
            else:
                sel = np.zeros(0, dtype=np.int64)
            snr = np.abs(tr["snr"][sel]) if len(sel) else np.zeros(0)
            if (
                self.snr_abort_threshold is not None
                and len(snr)
                and snr.max() > self.snr_abort_threshold
            ):
                logger.info(
                    "We are seeing some *really* high SNRs in %s, let's "
                    "assume they aren't signals and just give up",
                    ifo,
                )
                out[ifo] = False
                continue
            if self.max_triggers_in_batch and len(sel) > self.max_triggers_in_batch:
                sel = sel[np.argsort(snr)[::-1][: self.max_triggers_in_batch]]
            if self.newsnr_threshold and self.power_do and len(sel):
                nsnr = ranking.newsnr(np.abs(tr["snr"][sel]), self._reduced_chisq(tr, sel))
                sel = sel[nsnr >= self.newsnr_threshold]
            rows[ifo] = sel
            if len(sel) and "pid" in tr:
                survivors.update(tr["pid"][sel].tolist())

        # Follow-up triggers of the primaries left: this stride's, and last
        # stride's for the windows' second parts
        if self.live_followup:
            parents = np.fromiter(survivors | self._carry_pids, dtype=np.int64)
            for ifo, sel in rows.items():
                tr = trigs.get(ifo, {})
                if len(tr.get("template_id", ())):
                    fup = np.flatnonzero(
                        tr["is_followup"].astype(bool) & np.isin(tr["pid"], parents)
                    )
                    rows[ifo] = np.concatenate([sel, fup])
            # Windows to finish next stride, of the primaries left only
            self._pending = collections.defaultdict(list)
            carry = set()
            for key, win in self._new_pending:
                if win[4] in survivors:
                    self._pending[key].append(win)
                    carry.add(win[4])
            self._carry_pids = carry
            self._new_pending = []

        for ifo, sel in rows.items():
            out[ifo] = self._format(
                trigs.get(ifo, {}), sel, data_readers[ifo], spans[ifo][0]
            )
        return out

    def _format(self, trigs, sel, data_reader, valid_start):
        """The trigger dict of LiveBatchMatchedFilter for rows ``sel``."""
        m = len(sel)
        fids = (
            trigs["template_id"][sel].astype(np.int64)
            if m
            else np.zeros(0, dtype=np.int64)
        )
        result = {
            key: self.param_table[key][fids] for key in self.param_table.dtype.names
        }
        snr = trigs["snr"][sel] if m else np.zeros(0, dtype=np.complex64)
        result["snr"] = np.abs(snr).astype(np.float32)
        result["coa_phase"] = np.angle(snr).astype(np.float32)
        tidx = trigs["time_index"][sel] if m else np.zeros(0, dtype=np.int64)
        result["end_time"] = data_reader.start_time + (tidx - valid_start) / float(
            data_reader.sample_rate
        )
        result["template_id"] = fids.astype(np.uint64)
        result["sigmasq"] = (
            trigs["sigmasq"][sel].astype(np.float32)
            if m
            else np.zeros(0, dtype=np.float32)
        )
        result["chisq"] = self._reduced_chisq(trigs, sel)
        result["chisq_dof"] = np.zeros(m, dtype=np.uint32)
        result["sg_chisq"] = np.ones(m, dtype=np.float32)
        if m and "chisq_dof" in trigs:
            dof = trigs["chisq_dof"][sel]
            done = dof > 0
            result["chisq_dof"][done] = dof[done]
        if m and "sg_chisq" in trigs:
            result["sg_chisq"] = trigs["sg_chisq"][sel].astype(np.float32)
        if self.live_followup:
            result["is_followup"] = (
                trigs["is_followup"][sel].astype(bool)
                if m
                else np.zeros(0, dtype=bool)
            )
        return result


__all__ = (
    "LiveHierMatchedFilter",
    "disable_transparent_huge_pages",
    "release_planning_memory",
    "split_groups",
    "shard_groups",
)
