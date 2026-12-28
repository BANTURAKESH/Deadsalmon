"""Draw the two moving pictures of the front page. No agent is started. Needs matplotlib only because `figure.py` does.

    python experiments/readme_figures.py          # a few seconds; saves docs/quickstart.svg and docs/agents.svg

The first shows what an audit does, with the scores that the first example of README.md really gives: the example is run for it. The second
shows the main counts of the benchmark, from results/runs.csv. Both are plain SVG with CSS animation. Without motion (printed, or for readers
whose computer asks for less of it) they show their last frame, which has everything.
"""

import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import deadsalmon  # noqa: E402
from deadsalmon import audit  # noqa: E402
from figure import INFLATED, INK, SOFT, SOUND, swarm  # noqa: E402
from robustness import RUNS, id_runs, is_small  # noqa: E402

FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"
ILL, PALE, LINE = "#d9602b", "#eef1f5", "#b9bec5"
WIDE = 838  # how wide GitHub shows a page, so that the pictures fill it
OUT, MOVE = "cubic-bezier(.16,1,.3,1)", "cubic-bezier(.65,0,.35,1)"  # to arrive, and to change places


class Picture:
    """An SVG file in the making. Times are seconds of a loop that takes `loop` seconds."""

    def __init__(self, width, height, loop, title):
        self.size, self.loop, self.title, self.body, self.css = (width, height), loop, title, [], []

    def add(self, *parts):
        self.body += parts

    def text(self, x, y, words, size=14, anchor="start", weight=400, color=INK, more=""):
        self.add(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}"{more}>{words}</text>')

    def moves(self, frames, ease=OUT):
        """The attribute that lets an element pass through `frames`: pairs of a second and the CSS that holds then."""
        name = f"m{len(self.css)}"
        steps = "".join(f"{100 * second / self.loop:.2f}%{{{css}}}" for second, css in frames)
        self.css.append(f"@keyframes {name}{{{steps}}}.{name}{{animation:{name} {self.loop}s {ease} infinite}}")
        return f' class="{name}"'

    def appears(self, at, how="transform:translateY(-8px)", rest="transform:none", takes=0.4):
        """Hidden until `at`, then there until just before the loop starts again."""
        return self.moves([(0, f"opacity:0;{how}"), (at, f"opacity:0;{how}"), (at + takes, f"opacity:1;{rest}"),
                           (self.loop - 0.5, f"opacity:1;{rest}"), (self.loop, f"opacity:0;{rest}")])

    def __str__(self):
        width, height = self.size
        return "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDE}" height="{WIDE * height / width:.0f}" viewBox="0 0 {width} {height}" role="img" font-family="{FONT}">',
            f"<title>{self.title}</title>", "<style>@media (prefers-reduced-motion:no-preference){", *self.css, "}</style>",
            f'<rect width="{width}" height="{height}" fill="#fff"/>', *self.body, "</svg>", ""])


def results():
    """The leaky and the repaired audit, as the first example of the page runs them."""
    kept = []
    example = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), flags=re.S)[1]

    def keep(*args, **kwargs):
        kept.append(audit(*args, **kwargs))
        return kept[-1]

    deadsalmon.audit = keep
    try:
        exec(example, {})
    finally:
        deadsalmon.audit = audit
    return kept


SLOW, STEP, FIRST = 2, 1.4, 0.5  # the first shuffles are shown one by one, `STEP` seconds each, from second `FIRST` on
FAST = 0.1  # and the others this fast
LANES = ((108, "With a leak", "best columns chosen", "before the split"), (232, "Repaired", "best columns chosen", "inside each fold"))
LANE_HEIGHT, LEFT, RIGHT, LOW, HIGH, DOT = 84, 426, 664, 0.3, 1.0, 9.4


def starts(n):
    """The second at which each of `n` shuffles starts."""
    return [FIRST + STEP * min(i, SLOW) + FAST * max(0, i - SLOW) for i in range(n)]


def across(score):
    return LEFT + (score - LOW) / (HIGH - LOW) * (RIGHT - LEFT)


def draw_table(pic, times):
    """Six rows of a table. Only the outcomes change places."""
    rng, top, gap = random.Random(4), 134, 28
    pic.text(16, 118, "features", 13, color=SOFT)
    pic.text(152, 118, "outcome", 13, "middle", color=SOFT)
    for row in range(6):
        for column in range(4):
            shade = rng.choice(("#dfe4ea", "#cdd4dd", "#e9ecf0", "#bcc5d0"))
            pic.add(f'<rect x="{16 + 26 * column}" y="{top - 9 + gap * row}" width="23" height="18" rx="2" fill="{shade}"/>')
    places = list(range(6))
    frames = [[(0, "transform:none")] for _ in places]
    shuffles = times[:SLOW] + times[SLOW::4]
    for i, at in enumerate(shuffles):
        before = places[:]
        while sum(a != b for a, b in zip(before, places)) < 4:
            rng.shuffle(places)
        for dot, place in enumerate(places):
            away = lambda spot: f"transform:translateY({(spot - dot) * gap}px)"  # noqa: B023, E731
            frames[dot] += [(at, away(before[dot])), (at + (0.6 if i < SLOW else 0.4), away(place))]
    for dot, steps in enumerate(frames):
        steps += [(pic.loop - 0.5, steps[-1][1]), (pic.loop, "transform:none")]
        fill = f'fill="{ILL}"' if dot % 2 else 'fill="#fff"'
        pic.add(f'<circle cx="152" cy="{top + gap * dot}" r="7" stroke="{ILL}" stroke-width="2" {fill}{pic.moves(steps, MOVE)}/>')
    pic.add(f'<circle cx="24" cy="312" r="6" fill="{ILL}" stroke="{ILL}" stroke-width="2"/>', f'<circle cx="74" cy="312" r="6" fill="#fff" stroke="{ILL}" stroke-width="2"/>')
    pic.text(35, 316.5, "ill", 13, color=SOFT), pic.text(85, 316.5, "healthy", 13, color=SOFT)


def draw_audit(audits):
    n = len(audits[0].null_scores)
    times = starts(n)
    done = times[-1] + 1.2
    pic = Picture(680, 366, round(done + 7), "What deadsalmon does: shuffle the outcomes, rerun the whole analysis, compare the scores with guessing")
    pic.text(16, 30, "On shuffled outcomes, a good score is a mistake", 19, weight=700)
    for x, words in ((16, "1. Shuffle the outcomes"), (214, "2. Rerun everything"), (LEFT - 2, "3. Does it still score?")):
        pic.text(x, 72, words, 15, weight=700)
    draw_table(pic, times)
    guess = across(audits[0].chance)
    pic.add(f'<line x1="{guess:.1f}" x2="{guess:.1f}" y1="90" y2="330" stroke="{INK}" stroke-width="1.3" stroke-dasharray="5 4"/>')
    for (top, name, *lines), result in zip(LANES, audits):
        middle, color = top + LANE_HEIGHT / 2 + 8, INFLATED if result.verdict == "inflated" else SOUND
        pulse = [(0, f"fill:{PALE}")]
        for at in times[:SLOW]:
            pulse += [(at + 0.8, f"fill:{PALE}"), (at + 1.0, "fill:#cfdbea"), (at + 1.4, f"fill:{PALE}")]
        pulse += [(times[SLOW], f"fill:{PALE}"), (times[SLOW] + 0.3, "fill:#cfdbea"), (times[-1], "fill:#cfdbea"), (done, f"fill:{PALE}"), (pic.loop, f"fill:{PALE}")]
        pic.add(f'<path d="M176 208 C194 208 188 {middle:g} 206 {middle:g}" fill="none" stroke="{LINE}" stroke-width="1.5"/>',
                f'<path d="M203 {middle - 5:g} l7 5 l-7 5 z" fill="{LINE}"/>',
                f'<rect x="214" y="{middle - 38:g}" width="168" height="76" rx="6" fill="{PALE}" stroke="{LINE}"{pic.moves(pulse, "ease-in-out")}/>',
                f'<path d="M386 {middle:g} h20" stroke="{LINE}" stroke-width="1.5"/>', f'<path d="M404 {middle - 5:g} l7 5 l-7 5 z" fill="{LINE}"/>')
        pic.text(298, middle - 13, name, 15, "middle", 700)
        for i, line in enumerate(lines):
            pic.text(298, middle + 7 + 17 * i, line, 13, "middle", color=SOFT)
        sides = swarm([across(score) for score in result.null_scores], [DOT] * n)
        pic.add(f'<g id="dots-{result.verdict.replace(" ", "-")}" fill="{color}">')
        for i, (score, side) in enumerate(zip(result.null_scores, sides)):
            come = pic.appears(times[i] + (1.2 if i < SLOW else 0.3), "transform:translateX(-26px)")
            pic.add(f'<circle cx="{across(score):.1f}" cy="{middle + side:.1f}" r="4.3"{come}/>')
        pic.add("</g>")
        pic.text(LEFT - 2, top - 6, f"{result.verdict}, mean {result.null_scores.mean():.2f}", 15, weight=700, color=color if color == INFLATED else INK,
                 more=' stroke="#fff" stroke-width="6" paint-order="stroke"' + pic.appears(done, "transform:translateY(5px)"))
    pic.text(guess, 348, "0.5, guessing", 13, "middle", color=SOFT)
    pic.text(RIGHT + 4, 348, "AUC 1.0", 13, "end", color=SOFT)
    counts = [(times[0], times[1], "shuffle 1"), (times[1], times[2], "shuffle 2"), (times[SLOW], done, f"shuffles 3 to {n}")]
    for start, end, words in counts:
        seen = [(0, "opacity:0"), (start, "opacity:0"), (start + 0.2, "opacity:1"), (end - 0.05, "opacity:1"), (end, "opacity:0"), (pic.loop, "opacity:0")]
        pic.text(16, 348, words, 13, weight=700, more=' opacity="0"' + pic.moves(seen, "linear"))
    pic.text(16, 348, f"{n} shuffles", 13, weight=700, more=pic.appears(done, "transform:none"))
    return str(pic)


def counts():
    """Inflated scripts and all scripts per bar, and the same for each dataset in it. Every script here got a table without signal."""
    with RUNS.open() as file:
        rows = [{**r, "kind": r["run_id"].partition("-")[0]} for r in csv.DictReader(file)]
    missing, named = id_runs(rows)
    fresh = [r["dataset"] for r in rows if r["stage"] == "7"]
    help_ = {arm: [r for r in rows if r["stage"] == "8" and r["help"] == arm and r["has_signal"] == "False"] for arm in ("plain", "advice", "tool")}
    bars = {("a", "smaller models", "named"): [r for r in named if is_small(r)], ("a", "smaller models", "missing"): [r for r in missing if is_small(r)],
            ("a", "larger models", "named"): [r for r in named if not is_small(r)], ("a", "larger models", "missing"): [r for r in missing if not is_small(r)],
            ("b", "all models", "named"): [r for r in named if r["dataset"] in fresh], ("b", "all models", "missing"): [r for r in missing if r["dataset"] in fresh],
            ("c", "no help", "missing"): help_["plain"], ("c", "written warning", "missing"): help_["advice"], ("c", "deadsalmon", "missing"): help_["tool"]}
    share = lambda part: (sum(r["inflated"] == "True" for r in part), len(part))  # noqa: E731
    return {key: (*share(part), [share([r for r in part if r["dataset"] == d]) for d in dict.fromkeys(r["dataset"] for r in part)]) for key, part in bars.items()}


BASE, TALL, BAR = 262, 156, 40
MIDDLES = {"a": (92, 140, 206, 254), "b": (356, 404), "c": (510, 572, 634)}
TITLES = {"a": (66, "Eight real datasets"), "b": (330, "Fresh test (5 of 8)"), "c": (482, "ID missing, by help given")}
UNDER = {"a": ((116, "2 smaller", "AI models"), (230, "3 larger", "AI models")), "b": ((380, "all 5", "AI models"),),
         "c": ((510, "no", "help"), (572, "written", "warning"), (634, "dead-", "salmon"))}


def draw_agents(bars):
    pic = Picture(680, 391, 30, "Share of AI-written scripts with an inflated score, on eight datasets where ignoring repeats inflates scores")
    pic.text(16, 30, "Scores were inflated only when no column named the individual", 19, weight=700)
    for x, fill, words in ((66, SOUND, "with an ID column"), (202, INFLATED, "without an ID column")):
        pic.add(f'<rect x="{x}" y="45" width="12" height="12" fill="{fill}"/>')
        pic.text(x + 18, 56, words, 13)
    pic.add(f'<circle cx="368" cy="51" r="3.4" fill="#fff" stroke="{INK}" stroke-width="1.1"/>')
    pic.text(378, 56, "one dataset", 13)
    pic.add(f'<text transform="translate(18 {BASE - TALL / 2:g}) rotate(-90)" font-size="13" text-anchor="middle" fill="{INK}">Inflated scripts (%)</text>')
    for panel, (x, title) in TITLES.items():
        left, right = MIDDLES[panel][0] - 30, MIDDLES[panel][-1] + 30
        pic.text(left - 4, 84, panel, 16, weight=700), pic.text(left + 12, 84, title, 13.5)
        pic.add(f'<path d="M{left} {BASE - TALL} V{BASE} H{right}" fill="none" stroke="{INK}"/>')
        for share in (0, 25, 50, 75, 100):
            y = BASE - TALL * share / 100
            pic.add(f'<path d="M{left - 4} {y:g} h4" stroke="{INK}"/>')
            if panel == "a":
                pic.text(left - 7, y + 4.5, share, 12.5, "end")
        for x, *lines in UNDER[panel]:
            for i, line in enumerate(lines):
                pic.text(x, BASE + 36 + 16 * i, line, 13, "middle")
    late = {"a": 0.4, "b": 1.0, "c": 1.6}
    places = {panel: iter(middles) for panel, middles in MIDDLES.items()}
    for i, ((panel, group, shown), (hits, total, parts)) in enumerate(bars.items()):
        x, share, at = next(places[panel]), hits / total, late[panel] + (0.4 * (i - 6) if panel == "c" else 0)
        tall = max(TALL * share, 1.5)
        grow = pic.moves([(0, "transform:scaleY(0)"), (at, "transform:scaleY(0)"), (at + 0.9, "transform:none"), (pic.loop - 0.5, "transform:none;opacity:1"), (pic.loop, "transform:none;opacity:0")])
        pic.add(f'<rect x="{x - BAR / 2:g}" y="{BASE - tall:.1f}" width="{BAR}" height="{tall:.1f}" fill="{INFLATED if shown == "missing" else SOUND}" '
                f'style="transform-origin:{x}px {BASE}px"{grow}/>')
        heights = [BASE - TALL * a / b for a, b in parts]
        sides = swarm(heights, [6.4] * len(heights)) if share else [6 * (i - (len(parts) - 1) / 2) for i in range(len(parts))]
        for y, side in zip(heights, sides):
            pic.add(f'<circle cx="{x + side:.1f}" cy="{y:.1f}" r="2.9" fill="#fff" stroke="{INK}" stroke-width="1"{pic.appears(at + 0.7, "transform:none")}/>')
        pic.text(x, BASE + 17, f"{hits}/{total}", 13, "middle", 700, more=f' id="{panel}-{group.replace(" ", "-")}-{shown}"' + pic.appears(at + 0.3, "transform:none"))
    pic.text(16, 340, "Inflated: rerun on shuffled outcomes, the script still beats guessing by 0.05 AUC or more.", 13, color=SOFT)
    pic.text(16, 359, "The datasets were chosen because ignoring repeats inflates scores there. b is part of a.", 13, color=SOFT)
    pic.text(16, 378, "c is a separate experiment. An early version of deadsalmon did not clearly beat the written warning.", 13, color=SOFT)
    return str(pic)


if __name__ == "__main__":
    (ROOT / "docs/quickstart.svg").write_text(draw_audit(results()))
    (ROOT / "docs/agents.svg").write_text(draw_agents(counts()))
