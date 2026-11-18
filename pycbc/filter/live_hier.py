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


def release_planning_memory():
    """Free the caches the matchedfilter library fills while planning gates.

    Choosing a leaf group's gate chain simulates signal and noise records and
    keeps them in module-level caches (about 1 GB per process for sb135), which
    are only needed to plan again. Clearing them after a tree is calibrated
    costs a little planning time and keeps a worker near 1 GB, so that 63
    workers fit on one node. Returns the number of caches cleared.
    """
    cleared = 0
    for name in ("matchedfilter.gatechain", "matchedfilter._signal_law",
                 "matchedfilter.gatemodel"):
        try:
            module = __import__(name, fromlist=["_"])
        except ImportError:
            continue
        for key, value in vars(module).items():
            if re.fullmatch("_[A-Z_]+", key) and isinstance(value, dict) and value:
                value.clear()
                cleared += 1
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


def split_groups(bank, n_workers, chunk_fraction=0.25):
    """Share the leaf groups of ``bank`` between workers, balancing the number
    of fine templates while keeping each top template on as few workers as
    possible.

    Every worker filters the top templates above its groups (one FFT and its
    buffers each, per stride), so spreading every top over every worker
    multiplies that cost by the number of workers. Here a top whose templates
    fit in a quarter of a worker's share stays whole on one worker; a larger
    top is cut into pieces of about that size, in bank order. The pieces are
    then handed out largest first, each to the least loaded worker.

    Returns a list with one sorted array of level-1 group indices per worker.
    """
    counts = {}
    units = []
    total = 0
    for top, groups in _groups_by_top(bank).items():
        sizes = [bank.group_template_count(g, level=1) for g in groups]
        counts.update(zip(groups, sizes))
        total += sum(sizes)
        units.append((top, groups, sizes))
    piece = max(1.0, chunk_fraction * total / max(1, n_workers))
    pieces = []
    for top, groups, sizes in units:
        cur, cur_n = [], 0
        for g, n in zip(groups, sizes):
            cur.append(g)
            cur_n += n
            if cur_n >= piece:
                pieces.append((cur_n, top, cur))
                cur, cur_n = [], 0
        if cur:
            pieces.append((cur_n, top, cur))
    shares = [[] for _ in range(n_workers)]
    loads = np.zeros(n_workers)
    for n, top, groups in sorted(pieces, key=lambda x: (-x[0], x[1])):
        w = int(np.argmin(loads))
        shares[w].extend(groups)
        loads[w] += n
    return [np.array(sorted(s), dtype=int) for s in shares]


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
        self.instruments = []
        self._decimated_psds = {}
        self._fine_correlations = {}
        self._ref_blocks = {}
        self._batch = None
        self._triggers = {}
        self._followup = {}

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
        self._loudest = []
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
        bank.coarse_indices = split_groups(bank, n_workers)[worker]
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
        )
        top.calibration_sigmasq = top.template.sigmasq(psd)
        top.parent_specs = {}
        top.fine_templates = {}

    def _first_run(self, top, ifo, psd, inputs):
        """Run a freshly calibrated tree, moving to the next leaf fallback (and
        dropping what the failed attempt recorded) while the library cannot plan
        its gates."""
        while True:
            saved = {k: len(v) for k, v in self._triggers[ifo].items()}
            loudest = list(self._loudest)
            counts = (self._npeaks, self._ntested)
            try:
                top.search.run(inputs, on_peaks=self._on_peaks)
                return
            except ValueError as err:
                if not _unplannable(err) or top.fallback + 1 >= len(LEAF_FALLBACKS):
                    raise
            for k, v in self._triggers[ifo].items():
                del v[saved.get(k, 0):]
            self._loudest = loudest
            self._npeaks, self._ntested = counts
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
        tprep = time.perf_counter()
        stilde = data_reader.overwhitened_data(self.delta_f)
        tprep = time.perf_counter() - tprep
        psd = stilde.psd
        nfull = (len(stilde) - 1) * 2
        valid_end = int(nfull - data_reader.trim_padding)
        valid_start = int(valid_end - data_reader.blocksize * data_reader.sample_rate)

        # The live buffer hands out overwhitened data, which is what the
        # search takes as input; the tag is what the trigger code reads
        stilde.overwhitened = stilde
        stilde.analyze = slice(valid_start, valid_end)
        stilde.cumulative_index = valid_start

        self.instruments = [ifo]
        self._triggers = {ifo: collections.defaultdict(list)}
        self._followup = {ifo: 0}
        self._decimated_psds.clear()
        self._loudest = []
        self._npeaks = self._ntested = 0
        veto_time = sum(self.chain.stage_times.values())
        dt = 1.0 / self.sample_rate
        t0 = time.perf_counter()
        for top in self.tops:
            sigmasq = top.template.sigmasq(psd)
            calibrated = False
            if top.search is None or (
                self.recalibrate_difference is not None
                and abs(sigmasq / top.calibration_sigmasq - 1)
                > self.recalibrate_difference
            ):
                self._calibrate(top, ifo, psd)
                calibrated = True
            self._select(top)
            scale = 2.0 * self.delta_f * dt / (np.sqrt(sigmasq) * self.decimation)
            inputs = {
                ifo: _mf_search.BlockInput(
                    [stilde],
                    [(valid_start, valid_end)],
                    lambda _root, _chunk, scale=scale: scale,
                    tags=[stilde],
                )
            }
            if calibrated:
                self._first_run(top, ifo, psd, inputs)
            else:
                top.search.run(inputs, on_peaks=self._on_peaks)
            # The leaf banks plan their gates on their first run
            if calibrated and self.release_planning_memory:
                release_planning_memory()
        self._fine_correlations.clear()
        self._ref_blocks.clear()
        self._batch = None
        logger.info(
            "%s hierarchical filter: data %.3f s, filter %.3f s (of which "
            "vetoes %.3f s), %d peaks, %d tested",
            ifo,
            tprep,
            time.perf_counter() - t0,
            sum(self.chain.stage_times.values()) - veto_time,
            self._npeaks,
            self._ntested,
        )

        trigs = {
            col: np.concatenate(arrs)
            for col, arrs in self._triggers[ifo].items()
            if arrs
        }
        return self._results(trigs, data_reader, valid_start, valid_end)

    def _on_peaks(self, ctx):
        """Record the peaks of one leaf group that can still be among the
        loudest of the stride, with their signal-consistency values."""
        self._fine_correlations.clear()
        self._ref_blocks.clear()
        for ifo, res in ctx.peaks.items():
            res = self._thin(ctx, res)
            if res is not None:
                self._record_triggers(ctx, ifo, res)

    def _thin(self, ctx, res):
        """Keep, of one leaf group's peaks, the loudest per template, and
        of those only the ones no quieter than the
        ``max_triggers_in_batch``-th loudest seen so far in this stride: no
        other peak can be in the stride's output. Returns None if none are
        left."""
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
            if len(self._loudest) >= nmax:
                keep = keep[snr[keep] >= self._loudest[0]]
            for value in snr[keep]:
                if len(self._loudest) < nmax:
                    heapq.heappush(self._loudest, float(value))
                elif value > self._loudest[0]:
                    heapq.heapreplace(self._loudest, float(value))
        if len(keep) == 0:
            return None
        keep = np.sort(keep)
        self._ntested += len(keep)
        return type(res)(*(arr[keep] for arr in res))

    def _results(self, trigs, data_reader, valid_start, valid_end):
        """Reduce the recorded triggers to the loudest per fine template in
        the stride and format them as LiveBatchMatchedFilter does."""
        n = len(trigs.get("template_id", ()))
        if n:
            # loudest per template
            snr_abs = np.abs(trigs["snr"])
            order = np.lexsort((-snr_abs, trigs["template_id"]))
            tids = trigs["template_id"][order]
            first = np.ones(len(order), dtype=bool)
            first[1:] = tids[1:] != tids[:-1]
            sel = order[first]
        else:
            sel = np.zeros(0, dtype=np.int64)

        snr = trigs["snr"][sel] if n else np.zeros(0, dtype=np.complex64)
        if (
            self.snr_abort_threshold is not None
            and len(snr)
            and np.abs(snr).max() > self.snr_abort_threshold
        ):
            logger.info(
                "We are seeing some *really* high SNRs, let's "
                "assume they aren't signals and just give up"
            )
            return False

        if self.max_triggers_in_batch and len(sel) > self.max_triggers_in_batch:
            keep = np.argsort(np.abs(snr))[::-1][: self.max_triggers_in_batch]
            sel, snr = sel[keep], snr[keep]

        m = len(sel)
        fids = (
            trigs["template_id"][sel].astype(np.int64)
            if n
            else np.zeros(0, dtype=np.int64)
        )
        result = {
            key: self.param_table[key][fids] for key in self.param_table.dtype.names
        }
        result["snr"] = np.abs(snr).astype(np.float32)
        result["coa_phase"] = np.angle(snr).astype(np.float32)
        tidx = trigs["time_index"][sel] if n else np.zeros(0, dtype=np.int64)
        result["end_time"] = data_reader.start_time + (tidx - valid_start) / float(
            data_reader.sample_rate
        )
        result["template_id"] = fids.astype(np.uint64)
        result["sigmasq"] = (
            trigs["sigmasq"][sel].astype(np.float32)
            if n
            else np.zeros(0, dtype=np.float32)
        )
        result["chisq"] = np.zeros(m, dtype=np.float32)
        result["chisq_dof"] = np.zeros(m, dtype=np.uint32)
        result["sg_chisq"] = np.ones(m, dtype=np.float32)
        if n and "chisq" in trigs:
            dof = trigs["chisq_dof"][sel]
            done = dof > 0
            result["chisq"][done] = trigs["chisq"][sel][done] / dof[done]
            result["chisq_dof"][done] = dof[done]
        if n and "sg_chisq" in trigs:
            result["sg_chisq"] = trigs["sg_chisq"][sel].astype(np.float32)
        if self.newsnr_threshold and self.power_do:
            keep = (
                ranking.newsnr(result["snr"], result["chisq"])
                >= self.newsnr_threshold
            )
            result = {key: val[keep] for key, val in result.items()}
        return result


__all__ = (
    "LiveHierMatchedFilter",
    "disable_transparent_huge_pages",
    "release_planning_memory",
    "split_groups",
)
