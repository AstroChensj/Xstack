import os

import numpy as np
import pytest
from astropy.io import fits

from Xstack.Xstack import StreamingXstackRunner, XstackRunner
from Xstack.config import default_nh_file
from Xstack.utils.pi import read_pi, write_bkgpi, write_pi
from Xstack.utils.rsp import write_arf, write_rmf

NENE = 48      # number of model-energy bins (ARF grid / RMF MATRIX rows)
NCHAN = 48     # number of detector channels (PI grid / RMF EBOUNDS)
NSRC = 7
EXPO = 1000.0
REGA = 1.1e-3


def _make_grid():
    edges = np.linspace(0.1, 8.0, NENE + 1)
    iene_lo = edges[:-1].astype(np.float32)
    iene_hi = edges[1:].astype(np.float32)
    chan = np.arange(NCHAN)
    ene_lo = iene_lo  # detector channel grid identical to model grid
    ene_hi = iene_hi
    return chan, ene_lo, ene_hi, iene_lo, iene_hi


def _write_common_rmf(tmp_path, chan, ene_lo, ene_hi, iene_lo, iene_hi, rng):
    """A common eROSITA-style RMF: sparse random probability rows."""
    prob = np.zeros((NENE, NCHAN))
    for r in range(NENE):
        width = int(rng.integers(2, 8))
        lo = int(rng.integers(0, NCHAN - width))
        vals = rng.random(width)
        prob[r, lo:lo + width] = vals / vals.sum()
    rmf_fname = str(tmp_path / "erosita_common.rmf")
    write_rmf(
        chan=chan, ene_lo=ene_lo, ene_hi=ene_hi, iene_lo=iene_lo, iene_hi=iene_hi,
        prob=prob, rmf_fname=rmf_fname, expo=EXPO, rega=REGA, spec_type="STACKED",
    )
    return rmf_fname


def _write_source_products(
        tmp_path, tag, rng, chan, ene_lo, ene_hi, iene_lo, iene_hi, rmf_fname,
):
    """Write one source's PI/bkg/ARF with random but plausible properties."""
    specresp = (rng.random(NENE) * 80 + 20).astype(np.float32)
    arf_fname = str(tmp_path / f"{tag}_arf.fits")
    write_arf(
        arfene_lo=iene_lo, arfene_hi=iene_hi, specresp=specresp, arf_fname=arf_fname,
        detchans=NCHAN, expo=EXPO, rega=REGA, spec_type="STACKED",
    )

    pi = rng.integers(0, 40, NCHAN).astype(int)
    bkg = rng.integers(0, 60, NCHAN).astype(int)
    pi_fname = str(tmp_path / f"{tag}_pi.fits")
    bkg_fname = str(tmp_path / f"{tag}_bkg.fits")
    write_pi(
        chan=chan, pi=pi, pi_fname=pi_fname, expo=EXPO, rega=REGA,
        bkgpi_fname=bkg_fname, rmf_fname=rmf_fname, arf_fname=arf_fname,
        spec_type="STACKED", areascal=1.0, backscal=3.7e-3, corrscal=1.0,
    )
    write_bkgpi(
        chan=chan, bkgpi=bkg, bkgpierr=np.sqrt(bkg), bkgpi_fname=bkg_fname,
        expo=EXPO, rega=REGA, spec_type="STACKED", areascal=1.0,
        backscal=3.1e-1, corrscal=1.0,
    )
    return pi_fname, bkg_fname, arf_fname


@pytest.fixture
def sample(tmp_path):
    rng = np.random.default_rng(42)
    chan, ene_lo, ene_hi, iene_lo, iene_hi = _make_grid()
    rmf_fname = _write_common_rmf(tmp_path, chan, ene_lo, ene_hi, iene_lo, iene_hi, rng)
    z_lst = np.round(rng.uniform(0.05, 0.4, NSRC), 3)
    nh_lst = rng.uniform(0.0, 5e20, NSRC)
    srcids = list(101 + 7 * np.arange(NSRC))
    src_files = []
    for i in range(NSRC):
        src_files.append(_write_source_products(
            tmp_path, f"src{i:02d}", rng, chan, ene_lo, ene_hi, iene_lo, iene_hi, rmf_fname,
        ))
    return dict(
        rmf_fname=rmf_fname, z_lst=z_lst, nh_lst=nh_lst, srcids=srcids,
        src_files=src_files, tmp_path=tmp_path,
    )


def _stack_args(**overrides):
    args = dict(
        rspwt_method="SHP", shp_normalization="LEGACY",
        rspproj_gamma=2.0, int_rng=(1.0, 2.3), nh_file=default_nh_file,
        Nbkggrp=3, ene_trc=0.2, extended=False, nthreads=1,
        bootstrap=False, num_bootstrap=10, bootstrap_portion=1.0,
        same_target=False, do_cache=False,
    )
    args.update(overrides)
    return args


def _stream_stack_args(**overrides):
    """Stacking options applicable to StreamingXstackRunner."""
    stream_only = {"nthreads", "same_target"}
    return {k: v for k, v in _stack_args(**overrides).items() if k not in stream_only}


def _read_table(fname, extname="SPECTRUM"):
    with fits.open(fname) as hdu:
        data = hdu[extname].data
        out = {}
        for name in data.columns.names:
            col = data[name]
            if hasattr(col, "dtype") and col.dtype == object:
                # ragged variable-length column (e.g. RMF MATRIX): keep as
                # a list of per-row arrays
                out[name] = [np.asarray(row) for row in col]
            else:
                out[name] = np.array(col)
        return out


def _assert_columns_equal(std, stream, label):
    for colname in std:
        left, right = std[colname], stream[colname]
        if isinstance(left, list):
            assert len(left) == len(right), f"{label}.{colname}: row count differs"
            for k, (lrow, rrow) in enumerate(zip(left, right)):
                np.testing.assert_array_equal(
                    lrow, rrow, err_msg=f"{label}.{colname}[{k}] differs"
                )
        else:
            np.testing.assert_array_equal(
                left, right, err_msg=f"{label}.{colname} differs"
            )


@pytest.mark.parametrize("groups", [3, 10])
def test_streaming_matches_standard(sample, tmp_path, groups):
    src_files = sample["src_files"]
    pifile_lst = [f[0] for f in src_files]
    bkgpifile_lst = [f[1] for f in src_files]
    arffile_lst = [f[2] for f in src_files]
    rmffile_lst = [sample["rmf_fname"]] * NSRC

    std_prefix = str(tmp_path / "std_" / "stacked_")
    XstackRunner(
        pifile_lst=pifile_lst, arffile_lst=arffile_lst, rmffile_lst=rmffile_lst,
        z_lst=list(sample["z_lst"]), bkgpifile_lst=bkgpifile_lst,
        nh_lst=list(sample["nh_lst"]), srcid_lst=sample["srcids"],
        prefix=std_prefix, run_cmd="test standard", **_stack_args(Nbkggrp=groups),
    ).run()

    stream_prefix = str(tmp_path / "stream_" / "stacked_")
    runner = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"],
        prefix=stream_prefix, run_cmd="test streaming", **_stream_stack_args(Nbkggrp=groups),
    )
    for i in range(NSRC):
        runner.add_source_files(
            pifile=pifile_lst[i], arffile=arffile_lst[i], z=sample["z_lst"][i],
            bkgpifile=bkgpifile_lst[i], nh=sample["nh_lst"][i], srcid=sample["srcids"][i],
        )
    runner.finalize()

    # the stacked products must be bitwise identical
    for product in ("pi", "bkgpi", "arf", "rmf", "fene"):
        std_file = f"{std_prefix}{product}.fits"
        stream_file = f"{stream_prefix}{product}.fits"
        assert os.path.exists(std_file) and os.path.exists(stream_file)
        extname = "SPECTRUM" if product in ("pi", "bkgpi") else (
            "SPECRESP" if product == "arf" else ("FENERGY" if product == "fene" else "MATRIX")
        )
        std = _read_table(std_file, extname)
        stream = _read_table(stream_file, extname)
        _assert_columns_equal(std, stream, product)


def test_streaming_bootstrap_matches_standard(sample, tmp_path):
    src_files = sample["src_files"]
    pifile_lst = [f[0] for f in src_files]
    bkgpifile_lst = [f[1] for f in src_files]
    arffile_lst = [f[2] for f in src_files]
    rmffile_lst = [sample["rmf_fname"]] * NSRC
    num_bootstrap = 3

    args = _stack_args(bootstrap=True, num_bootstrap=num_bootstrap)
    std_prefix = str(tmp_path / "stdboot_" / "stacked_")
    XstackRunner(
        pifile_lst=pifile_lst, arffile_lst=arffile_lst, rmffile_lst=rmffile_lst,
        z_lst=list(sample["z_lst"]), bkgpifile_lst=bkgpifile_lst,
        nh_lst=list(sample["nh_lst"]), srcid_lst=sample["srcids"],
        prefix=std_prefix, run_cmd="test standard bootstrap", **args,
    ).run()

    stream_prefix = str(tmp_path / "streamboot_" / "stacked_")
    runner = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"], total_sources=NSRC,
        prefix=stream_prefix, run_cmd="test streaming bootstrap", **_stream_stack_args(bootstrap=True, num_bootstrap=num_bootstrap),
    )
    for i in range(NSRC):
        runner.add_source_files(
            pifile=pifile_lst[i], arffile=arffile_lst[i], z=sample["z_lst"][i],
            bkgpifile=bkgpifile_lst[i], nh=sample["nh_lst"][i], srcid=sample["srcids"][i],
        )
    runner.finalize()

    for k in range(num_bootstrap):
        std_pi = _read_table(f"{std_prefix}{k}_pi.fits")
        stream_pi = _read_table(f"{stream_prefix}{k}_pi.fits")
        np.testing.assert_array_equal(std_pi["COUNTS"], stream_pi["COUNTS"])
        np.testing.assert_array_equal(std_pi["STAT_ERR"], stream_pi["STAT_ERR"])

        std_arf = _read_table(f"{std_prefix}{k}_arf.fits", "SPECRESP")
        stream_arf = _read_table(f"{stream_prefix}{k}_arf.fits", "SPECRESP")
        np.testing.assert_array_equal(std_arf["SPECRESP"], stream_arf["SPECRESP"])


def test_streaming_checkpoint_resume_matches_standard(sample, tmp_path):
    """A run interrupted after 3 sources and resumed from its disk state
    must produce the same stacked products as an uninterrupted run."""
    src_files = sample["src_files"]
    pifile_lst = [f[0] for f in src_files]
    bkgpifile_lst = [f[1] for f in src_files]
    arffile_lst = [f[2] for f in src_files]
    rmffile_lst = [sample["rmf_fname"]] * NSRC

    std_prefix = str(tmp_path / "std_" / "stacked_")
    XstackRunner(
        pifile_lst=pifile_lst, arffile_lst=arffile_lst, rmffile_lst=rmffile_lst,
        z_lst=list(sample["z_lst"]), bkgpifile_lst=bkgpifile_lst,
        nh_lst=list(sample["nh_lst"]), srcid_lst=sample["srcids"],
        prefix=std_prefix, run_cmd="test standard", **_stack_args(),
    ).run()

    stream_prefix = str(tmp_path / "stream_" / "stacked_")
    state_file = str(tmp_path / "stream_" / "stack_state.fits")

    #--- first run: sources 0-2, then checkpoint (simulated interruption)
    runner1 = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"],
        prefix=stream_prefix, run_cmd="test streaming resume 1",
        state_file=state_file, **_stream_stack_args(),
    )
    for i in range(3):
        runner1.add_source_files(
            pifile=pifile_lst[i], arffile=arffile_lst[i], z=sample["z_lst"][i],
            bkgpifile=bkgpifile_lst[i], nh=sample["nh_lst"][i], srcid=sample["srcids"][i],
        )
    runner1.checkpoint()
    assert os.path.exists(state_file)

    #--- second run: resume from disk, add the remaining sources
    runner2 = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"],
        prefix=stream_prefix, run_cmd="test streaming resume 2",
        state_file=state_file, resume=True, **_stream_stack_args(),
    )
    assert runner2.Nsrc == 3
    for i in range(3):
        assert runner2.has_source(pifile_lst[i])
    for i in range(3, NSRC):
        runner2.add_source_files(
            pifile=pifile_lst[i], arffile=arffile_lst[i], z=sample["z_lst"][i],
            bkgpifile=bkgpifile_lst[i], nh=sample["nh_lst"][i], srcid=sample["srcids"][i],
        )
    runner2.finalize()

    for product in ("pi", "bkgpi", "arf", "rmf", "fene"):
        extname = "SPECTRUM" if product in ("pi", "bkgpi") else (
            "SPECRESP" if product == "arf" else ("FENERGY" if product == "fene" else "MATRIX")
        )
        std = _read_table(f"{std_prefix}{product}.fits", extname)
        stream = _read_table(f"{stream_prefix}{product}.fits", extname)
        _assert_columns_equal(std, stream, f"resume.{product}")


def test_streaming_resume_rejects_changed_configuration(sample, tmp_path):
    state_file = str(tmp_path / "state.fits")
    runner1 = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"], prefix=str(tmp_path / "cfg_"),
        state_file=state_file, **_stream_stack_args(),
    )
    src_files = sample["src_files"]
    runner1.add_source_files(
        pifile=src_files[0][0], arffile=src_files[0][2], z=sample["z_lst"][0],
        bkgpifile=src_files[0][1], nh=sample["nh_lst"][0], srcid=sample["srcids"][0],
    )
    runner1.checkpoint()

    with pytest.raises(RuntimeError, match="different"):
        StreamingXstackRunner(
            sample_rmf=sample["rmf_fname"], prefix=str(tmp_path / "cfg_"),
            state_file=state_file, resume=True,
            **_stream_stack_args(rspwt_method="FLX"),
        )


def test_streaming_resume_rejects_mismatched_rmf(sample, tmp_path):
    state_file = str(tmp_path / "state.fits")
    runner1 = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"], prefix=str(tmp_path / "grid_"),
        state_file=state_file, **_stream_stack_args(),
    )
    src_files = sample["src_files"]
    runner1.add_source_files(
        pifile=src_files[0][0], arffile=src_files[0][2], z=sample["z_lst"][0],
        bkgpifile=src_files[0][1], nh=sample["nh_lst"][0], srcid=sample["srcids"][0],
    )
    runner1.checkpoint()

    # a different common RMF (different grid) must not resume this state
    rng = np.random.default_rng(7)
    chan, ene_lo, ene_hi, iene_lo, iene_hi = _make_grid()
    other_rmf = _write_common_rmf(tmp_path, chan, ene_lo, ene_hi, iene_lo, iene_hi, rng)
    with pytest.raises(RuntimeError, match="common RMF"):
        StreamingXstackRunner(
            sample_rmf=other_rmf, prefix=str(tmp_path / "grid_"),
            state_file=state_file, resume=True, **_stream_stack_args(),
        )


def test_streaming_requires_bootstrap_total_sources(sample, tmp_path):
    with pytest.raises(ValueError, match="total_sources"):
        StreamingXstackRunner(
            sample_rmf=sample["rmf_fname"], prefix=str(tmp_path / "x_"),
            bootstrap=True, num_bootstrap=2,
        )


def test_streaming_finalize_without_sources(sample, tmp_path):
    runner = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"], prefix=str(tmp_path / "empty_"),
    )
    with pytest.raises(RuntimeError, match="No sources"):
        runner.finalize()


def test_streaming_channel_grid_mismatch(sample, tmp_path):
    runner = StreamingXstackRunner(
        sample_rmf=sample["rmf_fname"], prefix=str(tmp_path / "bad_"),
    )
    src_files = sample["src_files"]
    # a PI with a channel grid longer than the RMF EBOUNDS must be rejected
    bad_pi = str(sample["tmp_path"] / "bad_pi.fits")
    chan, _, _, iene_lo, _ = _make_grid()
    write_pi(
        chan=np.append(chan, chan[-1] + 1), pi=np.zeros(NCHAN + 1, dtype=int),
        pi_fname=bad_pi, expo=EXPO, rega=REGA, rmf_fname=sample["rmf_fname"],
        arf_fname=src_files[0][2], spec_type="STACKED",
    )
    with pytest.raises(ValueError, match="channel grid"):
        runner.add_source_files(
            pifile=bad_pi, arffile=src_files[0][2], z=0.1,
        )


def test_read_pi_roundtrip(sample):
    # sanity: the synthetic PI files are readable and have integer counts
    pi_fname = sample["src_files"][0][0]
    chan, counts, _ = read_pi(pi_fname)
    assert len(chan) == NCHAN
    assert np.issubdtype(counts.dtype, np.integer)

def _standard(sample, prefix, indices, **kwargs):
    files = [sample["src_files"][i] for i in indices]
    return XstackRunner(
        pifile_lst=[f[0] for f in files], bkgpifile_lst=[f[1] for f in files],
        arffile_lst=[f[2] for f in files], rmffile_lst=[sample["rmf_fname"]] * len(files),
        z_lst=sample["z_lst"][indices].tolist(), nh_lst=sample["nh_lst"][indices].tolist(),
        srcid_lst=np.asarray(sample["srcids"])[indices].tolist(), prefix=str(prefix), run_cmd="test",
        **_stack_args(**kwargs),
    )


def _compare_products(left, right, exact=True):
    for product in ("pi", "bkgpi", "arf", "rmf", "fene"):
        with fits.open(f"{left}{product}.fits") as a, fits.open(f"{right}{product}.fits") as b:
            assert [h.name for h in a] == [h.name for h in b]
            for x, y in zip(a[1:], b[1:]):
                for key in ("EXPOSURE", "REGAREA", "BACKSCAL", "AREASCAL", "CORRSCAL"):
                    assert x.header.get(key) == y.header.get(key)
                assert x.columns.names == y.columns.names
                for col in x.columns.names:
                    u, v = x.data[col], y.data[col]
                    pairs = zip(u, v) if u.dtype.kind == "O" else [(u, v)]
                    assert len(u) == len(v)
                    for p, q in pairs:
                        if exact or np.asarray(p).dtype.kind != "f":
                            np.testing.assert_array_equal(p, q, err_msg=col)
                        else:
                            np.testing.assert_allclose(p, q, rtol=1e-12, atol=0, err_msg=col)


@pytest.mark.parametrize("method,norm,same", [
    ("SHP", "LEGACY", False), ("SHP", "FLX", False), ("SHP", "LMN", False),
    ("FLX", "LEGACY", False), ("LMN", "LEGACY", False), ("FLX", "LEGACY", True),
])
def test_bootstrap_matches_explicit_draw(sample, tmp_path, method, norm, same):
    for i, (pi, _, _) in enumerate(sample["src_files"]):
        with fits.open(pi, mode="update") as hdus:
            hdus["SPECTRUM"].header["EXPOSURE"] = EXPO + i
            hdus["SPECTRUM"].header["BACKSCAL"] = 0.001 * (1 + i)
    opts = dict(rspwt_method=method, shp_normalization=norm, same_target=same)
    runner = _standard(sample, tmp_path / "boot_", np.arange(NSRC),
                       bootstrap=True, num_bootstrap=2, bootstrap_portion=0.8, **opts)
    runner.run()
    for k, counts in enumerate(runner.bwt_lst_rlz):
        draw = np.repeat(np.arange(NSRC), counts)
        prefix = tmp_path / f"explicit{k}_"
        _standard(sample, prefix, draw, **opts).run()
        _compare_products(tmp_path / f"boot_{k}_", prefix, exact=False)

@pytest.mark.parametrize("method,norm", [
    ("SHP", "LEGACY"), ("SHP", "FLX"), ("SHP", "LMN"),
    ("FLX", "LEGACY"), ("LMN", "LEGACY"),
])
def test_stream_draw_resume_and_limits(sample, tmp_path, method, norm):
    opts = dict(bootstrap=True, num_bootstrap=2, Nbkggrp=10,
                rspwt_method=method, shp_normalization=norm)
    _standard(sample, tmp_path / "ref_", np.arange(NSRC), **opts).run()

    def stream(total=NSRC, resume=False):
        return StreamingXstackRunner(
            sample_rmf=sample["rmf_fname"], total_sources=total, resume=resume,
            state_file=str(tmp_path / "state.fits"), prefix=str(tmp_path / "stream_"),
            run_cmd="test", **_stream_stack_args(**opts),
        )

    runner = stream()
    with pytest.raises(FileNotFoundError):
        runner.add_source_files("missing.pi", "missing.arf", 0.1)
    assert not runner.has_source("missing.pi")
    for i, (pi, bkg, arf) in enumerate(sample["src_files"]):
        if i == 3:
            with pytest.raises(ValueError, match="total_sources"):
                runner.finalize()
            runner.checkpoint()
            with pytest.raises(RuntimeError, match="total_sources"):
                stream(NSRC + 1, resume=True)
            runner = stream(resume=True)
        runner.add_source_files(pi, arf, sample["z_lst"][i], bkgpifile=bkg,
                                nh=sample["nh_lst"][i], srcid=sample["srcids"][i])
    with pytest.raises(ValueError, match="total_sources"):
        runner.add_source_files("extra.pi", "extra.arf", 0.1)
    assert not runner.has_source("extra.pi")
    runner.finalize()
    for k in range(2):
        _compare_products(tmp_path / f"ref_{k}_", tmp_path / f"stream_{k}_")
