# SPDX-License-Identifier: MIT
"""Adversarial scalar replay checks. The portable suite needs only pytest."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import recompute_benchmark_stats_1_12 as stats

A1, A2, A3, A4, A5, A6 = stats.IMAGE
A7, A8, A9 = stats.A7, stats.A8, stats.A9
FILES = stats.archive_paths()
DEVELOPMENT = ("dev_settling", "dev_runtime", "dev_prefix", "dev_order", "dev_null")
GATES = DEVELOPMENT + ("all_rows", "causal_prefix", "closed_loop_nrmse", "gaussian_null",
                       "noise_injection_monotonicity", "scan_order_invariance", "tip_blunting_and_echo")


@pytest.fixture
def archives():
    return tuple(stats.read(p) for p in FILES)


def case(data, i):
    item = data["cases"][i]
    return item.get("metrics", item)


def verify(*args):
    return stats.check_public(*args)


def test_scalar_release(archives):
    result = verify(*archives)
    with pytest.raises(ValueError, match="development_metrics"):
        verify(*archives[:2])
    gates = result["promotion_gates"]
    assert gates == archives[1]["promotion_gates"] and set(gates) == set(GATES)
    assert sum(gates.values()) == 11 and all(type(v) is bool for v in gates.values())
    assert result["outcome_branch"] == "MIXED_OUTCOME"
    assert result["missed_checks"] == ["closed_loop_nrmse"]
    assert result["winner_arm_name"] is archives[1]["winner_arm_name"] is None
    assert result["promotion_passed"] is result["jev_promoted"] is False
    loop = result["closed_loop"]
    assert loop["best_naive"] == A3
    assert [loop[k][A3] for k in ("wins", "ties", "losses")] == [9, 20, 21]
    assert loop["joint_wins"] == 9 and loop["blowups"] == 0
    assert loop["arms"][A6]["paired_mean_percent"] == pytest.approx(.024166088)
    assert loop["arms"][A3]["paired_mean_a6_minus_arm"] == pytest.approx(.00026667498)
    assert loop["arms"][A3]["wins_vs_a6"] == 21
    assert result["arms"][A3]["double_tip_auroc"] == 42/256
    assert result["arms"][A6]["echo_pairs"] == 256
    assert result["arms"][A6]["noise_pass"] == result["arms"][A6]["tip_pass"] == 16
    assert result["signed_errors_nm"]["radius_nm"]["n"] == 38
    assert result["signed_errors_nm"]["radius_nm"]["bias"] == pytest.approx(19.988125628)
    assert result["signed_errors_nm"]["noise_nm"]["bias"] < 0
    for group, n in ((stats.REAL, 96), (stats.TWIN, 300)):
        assert result["trajectories"][group]["pooled"][A6]["calibrated"]["n"] == n


def test_isolated_portable_cli(tmp_path):
    script = tmp_path/"scripts"/Path(stats.__file__).name
    script.parent.mkdir()
    shutil.copyfile(stats.__file__, script)
    folder = tmp_path/"results"
    folder.mkdir()
    cmd = [sys.executable, "-I", "-S", str(script)]
    for src, name in zip(FILES[:2], ("per_case_metrics", "benchmark_summary")):
        shutil.copyfile(src, folder/(name+".json"))
    result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    assert result.returncode != 0 and "development_metrics.json" in result.stderr
    shutil.copyfile(FILES[2], folder/"development_metrics.json")
    result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, check=True)
    assert "displays recomputed" in result.stdout and "9/20/21" in result.stdout
    assert "11/12 gates passed  missed=closed_loop_nrmse  winner_arm_name=null" in result.stdout
    altered = stats.read(FILES[1])
    altered["arms_detail"][A6]["closed_loop_mean_nrmse"] += .000002
    (folder/"benchmark_summary.json").write_bytes(stats.canonical(altered))
    result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    assert result.returncode != 0 and "closed_loop_mean_nrmse" in result.stderr


def test_unmodified_manifest_layout(tmp_path):
    script = tmp_path/"scripts"/Path(stats.__file__).name
    script.parent.mkdir()
    shutil.copyfile(stats.__file__, script)
    report = tmp_path/"submission/challenge_1_12"
    report.mkdir(parents=True)
    shutil.copyfile(FILES[0], report/"per_case_metrics_public.json")
    shutil.copyfile(FILES[1], report/"benchmark_summary_public.json")
    dev = tmp_path/stats.SUPPLEMENT.relative_to(ROOT)
    dev.parent.mkdir(parents=True)
    shutil.copyfile(FILES[2], dev)
    result = subprocess.run([sys.executable, "-I", "-S", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert "displays recomputed" in result.stdout


@pytest.mark.parametrize("change", [
    "duplicate case", "record order", "wrong probe", "failure", "numeric bool", "drop ladder",
    "noise ranks", "tip ranks", "echo direction", "other echo", "faint NRMSE drift",
    "unpaired initial", "excursion", "wrong null", "wrong sign", "wrong target", "abstention",
    "k=1", "wear class", "raw probability", "calibrated probability", "missing prefix", "native flag",
    "changed provenance", "input count", "compensating changes", "prefix failure", "lag units",
])
def test_mutated_observations_rejected(archives, change):
    data, report, dev = archives
    rows = data["cases"]
    real, twin = case(data, 0), case(data, 16)
    single = next(case(data, i) for i in range(16, 66) if not case(data, i)["targets"]["double"])
    def loop(key, value):
        if "loop" in twin:
            twin["loop"][A3][key] = value
        else:
            twin["loop_"+key][A3] = value
    if change == "duplicate case":
        rows[-1] = rows[-2]
    elif change == "record order":
        rows[1], rows[2] = rows[2], rows[1]
    elif change == "wrong probe":
        real["probe"] = "Diana"
    elif change == "failure":
        rows[2]["failed"] = True
    elif change == "numeric bool":
        rows[2]["failed"] = 0
    elif change == "drop ladder":
        del real["scores"]["n150"]
    elif change == "noise ranks":
        real["scores"]["n300"][A1] = -1000.
    elif change == "tip ranks":
        real["scores"]["r40"][A3] = -1000.
    elif change == "echo direction":
        real["features"]["echo"]["echo_z"] = -1.e4
    elif change == "other echo":
        real["scores"]["echo"][A1] = 1.e4
    elif change == "faint NRMSE drift":
        old = twin["loop"][A3]["nrmse"] if "loop" in twin else twin["loop_nrmse"][A3]
        loop("nrmse", old+.00011)
    elif change == "unpaired initial":
        loop("initial", 9.)
    elif change == "excursion":
        loop("blowup", True)
    elif change == "wrong null":
        twin["null_quality"] = .15
    elif change == "wrong sign":
        single["features"]["noise_nm"] += .02
    elif change == "wrong target":
        single["targets"]["double"] = True
    elif change == "abstention":
        single["features"]["radius_available"] = False
    elif change == "k=1":
        real["wear"][0]["k"] = 1
    elif change == "wear class":
        real["wear"][0]["label"] = True
    elif change == "raw probability":
        twin["wear"][0][A7]["raw"] = .5
    elif change == "calibrated probability":
        real["wear"][0][A6]["calibrated"] = .3
    elif change == "missing prefix":
        twin["wear"].pop()
    elif change == "native flag":
        real["features"]["native"]["noisy"] = not real["features"]["native"]["noisy"]
    elif change == "changed provenance":
        data["rows_sha256"] = "0"*64
    elif change == "input count":
        data["count"] = 65
    elif change == "compensating changes":
        for i, dx in ((0, .1), (1, -.1)):
            case(data, i)["features"]["native"]["drift_nm"] += dx
    elif change == "prefix failure":
        real["causal_prefix"] = False
    elif change == "lag units":
        real["features"]["lag"]["lag_nm"] *= 1.e-9
    with pytest.raises(ValueError):
        verify(data, report, dev)


@pytest.mark.parametrize("path, replacement", [
    (("outcome_branch",), "PROMOTION_PASS"),
    (("promotion_passed",), 0),
    (("promotion_gates", "dev_null"), 1),
    (("winner_arm_name",), A6),
    (("table_columns", 4), "Mean NRMSE"),
    (("table_columns", 0), "Arm"),
    (("table_footnote",), "Altered footnote."),
    (("public_tables", "wear_validation", "rows", "SiQual-Jev (LoRA cascade)", 0), "2.98e-18"),
    (("public_tables", "jev_controls", "rows", "LoRA, deployment", 1), "6/6 (0.480–0.520)"),
    (("jev_promoted",), True),
    (("primary_arm",), A3),
    (("verdict_sha256",), "a"*64),
    (("denominators", "fresh_prefixes"), 299),
    (("arms_detail", A6, "closed_loop_mean_nrmse"), .8036064),
    (("arms_detail", A3, "double_tip_auroc"), 42/255),
    (("arms_detail", A6, "tip_pass"), 16.0),
    (("arms_detail", A8, "trajectory_cell_str"), "0.24"),
    (("public_table_rows", stats.LABELS[8], 4), "unseen"),
    (("public_table_rows", stats.LABELS[0], 0), "16/16"),
    (("public_table_rows", stats.LABELS[5], 3), "29/50 joint"),
    (("public_table_rows", stats.LABELS[9], 4), "run"),
    (("kpis", 2, "sub"), "Mean NRMSE 0.8036 (-0.02% vs naive_fb_rms)"),
    (("kpis", 3, "value"), "6/6 Empty-Prompt Abstention"),
    (("key_findings", 2), "The model abstained on 6/6."),
    (("fresh_null", "passed"), 49),
    (("signed_errors_nm", "noise_nm", "bias"), .00094042),
    (("signed_errors_nm", "radius_nm", "n"), 50),
    (("trajectories", stats.REAL, "pooled", A6, "calibrated", "brier"), 0.),
    (("trajectories", stats.TWIN, "pooled", A7, "calibrated", "ece"), 0.),
    (("trajectories", stats.REAL, "by_probe", "Diana", A7, "raw", "auroc"), 0.),
    (("real_heldout_summary", "by_probe", "Clara", "q_frc"), 0.),
])
def test_mutated_summary_rejected(archives, path, replacement):
    summary = archives[1]
    item = summary
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = replacement
    with pytest.raises(ValueError):
        verify(*archives)


@pytest.mark.parametrize("gate", GATES)
def test_each_public_gate_is_verified(archives, gate):
    gates = archives[1]["promotion_gates"]
    gates[gate] = not gates[gate]
    with pytest.raises(ValueError, match="public.promotion_gates."+gate):
        verify(*archives)


@pytest.mark.parametrize("key", ["promotion_gates", "winner_arm_name"])
def test_missing_decision_fields_rejected(archives, key):
    del archives[1][key]
    with pytest.raises(ValueError, match="missing public fields"):
        verify(*archives)


@pytest.mark.parametrize("gate", DEVELOPMENT)
def test_gate_recomputed_before_digest_check(archives, gate):
    dev = archives[2]
    record = dev["engineering"][gate]
    if gate == "dev_settling":
        record["scans"]["Albert_A_1.nhf"]["noisy"] = True
        changes = dict(passed=False)
    elif gate == "dev_runtime":
        times = dev["warm_seconds"]
        times[times.index(max(times))] = 1.
        changes = dict(max_seconds=1.)
    elif gate == "dev_null":
        record["values"][0] = .15
        changes = dict(maximum=.15, passed=49)
    else:
        record["values"][0] = False
        changes = dict(passed=23)
    with pytest.raises(ValueError, match=gate):
        stats.engineering_gates(dev)
    record.update(changes)
    assert stats.engineering_gates(dev) == {k: k != gate for k in DEVELOPMENT}
    with pytest.raises(ValueError, match="public.promotion_gates."+gate):
        verify(*archives)


@pytest.mark.parametrize("gate", DEVELOPMENT)
def test_missing_engineering_record_rejected(archives, gate):
    del archives[2]["engineering"][gate]
    with pytest.raises(ValueError, match="five development engineering records"):
        verify(*archives)


@pytest.mark.parametrize("change", ["order", "stripped", "warm time", "calibrated", "raw", "routing"])
def test_altered_development_supplement_rejected(archives, change):
    extra = archives[2]
    row = extra["dev_real"][0]
    if change == "order":
        row["probe"] = "Bob"
    elif change == "stripped":
        extra["controls"][A9]["deployment"]["stripped"][0] = .5
    elif change == "warm time":
        extra["warm_seconds"][0] = 2.
    elif change == "calibrated":
        row[A9]["verifier"] = .5
    elif change == "raw":
        row[A8]["semantic_logits"][0] += .1
    elif change == "routing":
        row["quality_score"] = .80
    with pytest.raises(ValueError):
        verify(*archives)


@pytest.mark.parametrize("invalid", [b'{"x":1,"x":2}', b'[NaN]', b'[Infinity]', b'[-Infinity]', b'[1e999]'])
def test_noncanonical_json(invalid):
    with pytest.raises(ValueError):
        stats.decode(invalid)


def test_rank_ties_and_gate_boundary():
    assert stats.auc([1, 2], [1, 3]) == 1.5/4
    assert stats.rho([5, 4, 3, 1, 2]) == -.9
    assert stats.rho([3, 3, 3]) is None
    assert stats.rho([3, 2, 2, 1]) == pytest.approx(-.948683298)
    stats.check(.23+9.e-7, .23)
    with pytest.raises(ValueError):
        stats.check(.23+1.1e-6, .23)


def test_joint_criterion_and_zero_reference():
    def trial(i, wins):
        value = 0. if i == 49 else 1.
        end = dict.fromkeys(stats.IMAGE, value)
        end[A6] = .8 if i < wins else value
        end[A5] = .1  # the wavelet comparator is outside the joint criterion
        return dict(loop_nrmse=end, loop_blowup=dict.fromkeys(stats.IMAGE, False),
                    loop_initial=dict.fromkeys(stats.IMAGE, 1.))
    for wins in (39, 40):
        rows = [trial(i, wins) for i in range(50)]
        opt = stats.optimizer(rows)
        assert opt["joint_wins"] == wins and opt["passed"] is (wins == 40)
        assert opt["arms"][A6]["paired_n"] == 49
        assert opt["arms"][A6]["mean_nrmse"] == pytest.approx((49-.2*wins)/50)
        rows[49]["loop_blowup"][A6] = True
        assert not stats.optimizer(rows)["passed"]


def test_signed_bias_exclusions():
    def trial(double, available, noise, radius):
        return dict(targets=dict(double=double, noise_nm=1., radius_nm=2.),
                    features=dict(radius_available=available, noise_nm=noise, radius_nm=radius))
    errors = stats.signed_errors([trial(False, True, 0., 3.), trial(False, False, 1.5, 0.),
                                  trial(True, True, 100., 100.)])
    assert errors == {"noise_nm": dict(n=2, abstained=0, bias=-.25, mae=.75),
                      "radius_nm": dict(n=1, abstained=1, bias=1., mae=1.)}


def test_deployment_platt_checks_synthetic():
    example = dict(raw=.25, calibrated=.1)
    assert stats.calibrated(example, [2., 0.]) == pytest.approx(.1)
    with pytest.raises(ValueError, match="Platt"):
        stats.calibrated(example, [2., 1.e-6])
    with pytest.raises(ValueError, match="Platt"):
        stats.calibrated(dict(raw=0., calibrated=0.), [1., 0.])


def _parse_md_table_by_first(text: str, first_col: str):
    import re
    headers = None
    rows = []
    in_table = False
    for raw in text.splitlines():
        line = raw.strip()
        if not in_table:
            if line.startswith("|"):
                cells = [s.strip().strip("*`") for s in line.strip("|").split("|")]
                if cells and cells[0] == first_col:
                    headers = cells
                    in_table = True
            continue
        if line.startswith("|"):
            cells = [s.strip().strip("*`") for s in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            rows.append(cells)
        else:
            break
    return headers, rows


def _parse_html_table_by_id(text: str, table_id: str):
    import html, re
    m = re.search(rf'<table\b[^>]*id=["\']{re.escape(table_id)}["\'][^>]*>(.*?)</table>', text, re.S | re.I)
    assert m is not None, f"Missing HTML table {table_id}"
    headers, rows = [], []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", m.group(1), re.S | re.I):
        ths = re.findall(r"<th\b[^>]*>(.*?)</th>", tr, re.S | re.I)
        if ths:
            headers = [" ".join(html.unescape(re.sub(r"<[^>]*>", "", c)).split()) for c in ths]
        tds = re.findall(r"<td\b[^>]*>(.*?)</td>", tr, re.S | re.I)
        if tds:
            rows.append([" ".join(html.unescape(re.sub(r"<[^>]*>", "", c)).split()) for c in tds])
    return headers, rows


def _parse_html_footnotes(text: str):
    import html, re
    return [
        " ".join(html.unescape(re.sub(r"<[^>]*>", "", m.group(1))).split())
        for m in re.finditer(r'<p\b[^>]*class=["\']tbl-footnote["\'][^>]*>(.*?)</p>', text, re.S | re.I)
    ]


def test_cross_surface_headers_rows_and_footnote_pinned(archives):
    """Pin all five v1.0.2 tables (243 data cells) and both footnotes across README, report, and dashboard."""
    summary = archives[1]
    tables = summary["public_tables"]

    is_standalone = (ROOT / "results").is_dir() and not stats.RECEIPT.exists()
    readme_p = (ROOT / "README.md") if is_standalone else (ROOT / "submission/challenge_1_12/README_public.md")
    dash_p = (ROOT / "docs/dashboard/index.html") if is_standalone else (ROOT / "submission/challenge_1_12/dashboard_public.html")
    paper_p = ROOT / "submission/challenge_1_12/summary_2page_public.md"

    readme_txt = readme_p.read_text(encoding="utf-8")
    paper_txt = paper_p.read_text(encoding="utf-8")
    dash_txt = dash_p.read_text(encoding="utf-8")

    specs = (
        ("image_feedback", "Method", "arm-benchmark-table", True),
        ("wear_validation", "Wear verifier", "wear-validation-table", True),
        ("jev_controls", "Verifier / fold", "jev-controls-table", True),
        ("wear_protected", "Held-out wear verifier", "wear-protected-table", False),
        ("jev_diagnostics", "Diagnostic metric", "jev-diagnostics-table", False),
    )
    for tkey, first_col, html_id, in_pdf in specs:
        exp_hdr = tables[tkey]["columns"]
        exp_rows = [[k, *v] for k, v in tables[tkey]["rows"].items()]
        r_hdr, r_rows = _parse_md_table_by_first(readme_txt, first_col)
        assert r_hdr == exp_hdr and r_rows == exp_rows, f"README drift in {tkey}"
        d_hdr, d_rows = _parse_html_table_by_id(dash_txt, html_id)
        assert d_hdr == exp_hdr and d_rows == exp_rows, f"Dashboard drift in {tkey}"
        if in_pdf:
            p_hdr, p_rows = _parse_md_table_by_first(paper_txt, first_col)
            assert p_hdr == exp_hdr and p_rows == exp_rows, f"Paper drift in {tkey}"

    dash_fns = _parse_html_footnotes(dash_txt)
    for fn_key in ("image_feedback", "jev_controls"):
        exp_fn = tables[fn_key]["footnote"]
        assert exp_fn in " ".join(readme_txt.split()), f"README footnote drift in {fn_key}"
        assert exp_fn in " ".join(paper_txt.split()), f"Paper footnote drift in {fn_key}"
        assert exp_fn in dash_fns, f"Dashboard footnote drift in {fn_key}"

    # Adversarial mutation checks: single-cell, 1e-18 string, header, extra-row, or footnote drift must fail.
    bad_dash = dash_txt.replace("<td>0.8036</td>", "<td>0.8035</td>", 1)
    assert _parse_html_table_by_id(bad_dash, "arm-benchmark-table")[1] != [[k, *v] for k, v in tables["image_feedback"]["rows"].items()]
    bad_brier = dash_txt.replace("<td>2.99e-18</td>", "<td>2.98e-18</td>", 1)
    assert _parse_html_table_by_id(bad_brier, "wear-validation-table")[1] != [[k, *v] for k, v in tables["wear_validation"]["rows"].items()]
    bad_hdr = readme_txt.replace("| Method |", "| Arm |", 1)
    assert _parse_md_table_by_first(bad_hdr, "Method")[0] != tables["image_feedback"]["columns"]
    bad_extra = readme_txt.replace(
        "| Raw roughness (Sq) | 0/16 (+1.000) | 16/16 (-1.000) | 0.973 | 2.2027 | +176.91% | 4 |",
        "| Raw roughness (Sq) | 0/16 (+1.000) | 16/16 (-1.000) | 0.973 | 2.2027 | +176.91% | 4 |\n| Extra model | – | – | – | – | – | 0 |",
        1,
    )
    assert _parse_md_table_by_first(bad_extra, "Method")[1] != [[k, *v] for k, v in tables["image_feedback"]["rows"].items()]
    bad_fn = dash_txt.replace("echo AUROC pools 256 pairs", "echo AUROC pools 128 pairs", 1)
    assert tables["image_feedback"]["footnote"] not in _parse_html_footnotes(bad_fn)
