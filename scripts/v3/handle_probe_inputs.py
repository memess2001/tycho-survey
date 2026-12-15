"""Frozen evaluation inputs for Tycho Survey v3 Stage-1 Route-C Handle Probe (spec v0.2).

Frozen and committed BEFORE any production checkpoint scan:
  1. CORE_PASSAGES (imported verbatim from scripts/v3/probes.py, 32 expository passages).
  2. ALT_PASSAGES (32 disjoint, stylistically varied passages: narrative fiction, dialogue,
     source code/config, checklists, procedural instructions, journalism, mathematics, memos,
     legal/contractual clauses, and reviews — each ~135-175 words so tokenization exceeds 128
     tokens across Pythia, OLMo-1, and OLMo-2 tokenizers without wrapping).
  3. Deterministic D_rand_bos generator (stdlib random.Random(20261215), zero PyTorch/NumPy
     version dependence) with explicit per-family non-special vocabulary ranges.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from probes import CORE_PASSAGES

# ---------------------------------------------------------------------------
# Frozen Alternate Corpus: 32 Disjoint, Multi-Genre Passages
# ---------------------------------------------------------------------------

ALT_PASSAGES: list[str] = [
    # 1. Narrative fiction
    (
        "Mira checked the brass barometer above the pantry door before pulling on her wool coat. "
        "The needle had dropped three notches since breakfast, and the harbor bell down on the spit "
        "was already ringing its flat, damp warning every twenty seconds. Out on the porch, salt "
        "spray clung to the railing like fine sugar. Her brother stood by the shed coiled in yellow "
        "oilskins, squinting toward the channel markers where two crab boats were turning back early. "
        "'We can still haul the north line before noon,' he called over the gusts, though his hand "
        "stayed resting on the padlock. Mira shook her head and tossed him the thermos. 'Not today, "
        "Tomas. Last October you swore the squall would miss the cove, and we spent four hours "
        "bailing out the skiff with a soup pot while the tide ate our boots.'"
    ),
    # 2. Conversational dialogue
    (
        "A: Did you get a chance to look at the train schedule for Friday morning?\n"
        "B: Yeah, there's an express leaving at 7:15 that gets us into Sendai just before nine, "
        "and a slower local twenty minutes later that stops at every tiny coastal station.\n"
        "A: Let's take the 7:15 if seats are still left. I promised Kenji we'd meet him outside "
        "the east ticket gate before the workshop starts at 9:30.\n"
        "B: Good idea, though remember we still need to print the handouts and grab batteries for "
        "the clicker. Do you have the updated slides on your laptop, or are they only in the shared "
        "folder? My connection at the hotel last night kept dropping every five minutes.\n"
        "A: I saved an offline PDF copy right after dinner and backed it up onto two USB drives, "
        "so even if the projector room has zero Wi-Fi we will be completely fine."
    ),
    # 3. Python source code snippet
    (
        "def merge_sorted_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    \"\"\"Merge overlapping or adjacent closed integer intervals [start, end].\"\"\"\n"
        "    if not intervals:\n"
        "        return []\n"
        "    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n"
        "    merged: list[tuple[int, int]] = [ordered[0]]\n"
        "    for start, end in ordered[1:]:\n"
        "        prev_start, prev_end = merged[-1]\n"
        "        if start <= prev_end + 1:\n"
        "            merged[-1] = (prev_start, max(prev_end, end))\n"
        "        else:\n"
        "            merged.append((start, end))\n"
        "    return merged\n\n"
        "# Example usage for compacting page-cache ranges before flushing dirty segments:\n"
        "dirty_pages = [(10, 14), (2, 5), (15, 20), (4, 8), (31, 35)]\n"
        "compact_runs = merge_sorted_intervals(dirty_pages)\n"
        "assert compact_runs == [(2, 8), (10, 20), (31, 35)]\n"
    ),
    # 4. Cooking recipe / procedural instructions
    (
        "Roasted Kabocha and Miso Soup (Serves 4)\n"
        "1. Preheat the oven to 205 C and line a heavy rimmed baking sheet with parchment paper.\n"
        "2. Halve one medium kabocha squash, scoop out the seeds with a metal spoon, and slice "
        "into two-centimeter wedges without peeling the green skin. Toss with two tablespoons of "
        "neutral oil, a pinch of coarse salt, and cracked black pepper.\n"
        "3. Roast for 28 to 32 minutes, flipping once halfway through, until the edges blister brown "
        "and a paring knife slides cleanly through the thickest flesh.\n"
        "4. Meanwhile, sweat one thinly sliced yellow onion and three cloves of minced garlic in a "
        "heavy pot over medium-low heat until translucent. Add four cups of kombu dashi and the "
        "roasted squash, simmer ten minutes, blend smooth off the heat, and whisk in three "
        "tablespoons of white miso paste without letting the pot boil again."
    ),
    # 5. News journalism
    (
        "OSAKA — Municipal transit officials announced on Tuesday that three commuter rail lines "
        "serving the northern suburbs will test dynamic platform-screen signage starting next month "
        "in an effort to reduce boarding bottlenecks during morning rush hour. Under the six-month "
        "trial, overhead optical counters installed inside incoming train cars will transmit real-time "
        "occupancy estimates to station displays ninety seconds before arrival, highlighting less "
        "crowded doors in green and saturated cars in amber. Commuter advocacy groups welcomed the "
        "investment but cautioned that signage alone cannot relieve platform congestion unless "
        "transfer corridors between the subway concourse and regional buses are widened. Agency "
        "planners said ridership logs from the pilot will be published openly each quarter alongside "
        "dwell-time measurements before any citywide rollout is submitted to the council for funding."
    ),
    # 6. Structured checklist / operations runbook
    (
        "Pre-Deployment Database Migration Checklist:\n"
        "- [ ] Confirm staging replay against an anonymized production snapshot finishes under 12 min.\n"
        "- [ ] Verify every new column either permits NULL or supplies a constant metadata-only default "
        "so PostgreSQL avoids rewriting the entire heap under an ACCESS EXCLUSIVE lock.\n"
        "- [ ] Create secondary B-tree indexes using CREATE INDEX CONCURRENTLY outside transaction "
        "blocks, and monitor pg_stat_progress_create_index for stalled vacuum workers.\n"
        "- [ ] Pin application release N-1 compatibility: old binary containers must ignore newly "
        "added columns and never fail strict schema assertions during rolling canary rollout.\n"
        "- [ ] Capture baseline p50/p95 query latency and replication lag metrics for 30 minutes "
        "before invoking the migration runner, and keep the tested rollback script open in a second "
        "terminal with on-call primary acknowledged."
    ),
    # 7. Mathematics / proof excerpt
    (
        "Proposition 4.2 (Cauchy-Schwarz in Inner-Product Spaces). Let V be a real vector space "
        "equipped with a symmetric positive-definite bilinear form <u, v>, and set ||u|| = sqrt(<u, u>). "
        "Then |<u, v>| <= ||u|| ||v|| for all u, v in V, with equality if and only if u and v are "
        "linearly dependent. Proof: If v = 0, both sides vanish and the pair {u, 0} is linearly "
        "dependent. Assume therefore that v != 0, and consider the quadratic polynomial p(t) = "
        "||u - t v||^2 = ||v||^2 t^2 - 2 <u, v> t + ||u||^2 for real scalars t. By positive "
        "definiteness, p(t) >= 0 for every real t, so its discriminant 4<u, v>^2 - 4||u||^2 ||v||^2 "
        "cannot be positive. Dividing by 4 and taking square roots yields the inequality. Equality "
        "holds precisely when p(t) vanishes at some real t*, which occurs iff u = t* v."
    ),
    # 8. Internal engineering memo
    (
        "MEMO — To: Hardware Validation Team | From: S. Takahashi | Date: October 14\n"
        "Subject: Thermal throttling observed on Rev-C power-supply boards during 48-hour burn-in\n"
        "During last weekend's chamber run at 45 C ambient, two of six Rev-C boards tripped their "
        "over-temperature latch at hour 31 while carrying 85% nominal load. Infrared imaging showed "
        "the hotspot centered on inductor L4 rather than the primary MOSFET bank, running 19 C "
        "warmer than the Rev-B reference unit under identical airflow. Checking the bill of materials "
        "revealed that our contract assembler substituted a higher-DCR ferrite core after the original "
        "part went on twelve-week allocation without triggering an engineering change notice. Before "
        "we authorize pilot batch production, please pull four boards from lot 2026-Q3, re-verify "
        "efficiency across 20% to 100% load, and lock the approved-vendor list on L4."
    ),
    # 9. Travel diary / personal essay
    (
        "The night bus out of Kanazawa smelled faintly of cedar floor cleaner and damp umbrellas. "
        "By midnight the highway climbed into thin mist, and the vending machines at the mountain "
        "rest stop glowed like small aquariums along the empty asphalt. I bought a can of hot corn "
        "soup mostly to warm my fingers and watched two truck drivers trade jokes while scraping "
        "frost off their side mirrors. Traveling slowly overland does something odd to your sense "
        "of distance: towns that look like adjacent dots on a phone map stretch out into real valleys "
        "with distinct accents, different roof tiles, and bakeries that open at five in the morning. "
        "When the curtains finally parted near dawn, the clouds had broken cleanly over terraced "
        "fields dusted in white, and nobody on the bus seemed in a hurry to stand up."
    ),
    # 10. Product review / consumer critique
    (
        "After six months of daily commuting with the Meridian 24L canvas backpack, I have mixed "
        "feelings about the redesign. The waxed duck fabric sheds light rain admirably and has "
        "already developed a handsome patina along the bottom corners without fraying. Equally "
        "impressive is the suspended laptop sleeve, which keeps a fourteen-inch machine three "
        "centimeters off the floor when you set the bag down hard on concrete. My frustration lies "
        "with the exterior pockets: the side bottle sleeve lacks elastic gussets, so once the main "
        "compartment is packed with a sweater and lunchbox, even a slim 500 ml flask refuses to "
        "slide in. Worse, the brass zipper pulls rattle constantly while walking briskly. If you "
        "carry light tech gear only, it is a durable pleasure; heavy packers should look elsewhere."
    ),
    # 11. Legal / software license clause style
    (
        "Section 7.4 (Escrow Release Conditions and Audit Rights). Upon written notice from Licensee "
        "accompanied by reasonable documentary evidence that Licensor has (a) ceased active "
        "commercial maintenance of the Covered Software for ninety consecutive calendar days, or "
        "(b) entered involuntary liquidation without an assignee assuming equivalent support "
        "obligations under Section 5, the Escrow Agent shall notify Licensor within five business "
        "days. Unless Licensor delivers a verified Cure Certificate within fifteen business days of "
        "receiving such notice, the Escrow Agent shall release one complete copy of the Deposit "
        "Materials to Licensee solely for internal operation, security patching, and bug remediation "
        "consistent with the scope of seats licensed hereunder. Licensee shall not sublicense, "
        "publish, or distribute the released source code to any unaffiliated third party."
    ),
    # 12. Shell / YAML configuration snippet
    (
        "# Production backup timer and rsync pipeline (systemd + rclone)\n"
        "set -euo pipefail\n"
        "BACKUP_ROOT=\"/srv/snapshots/daily\"\n"
        "STAMP=\"$(date -u +%Y%m%dT%H%M%SZ)\"\n"
        "TARGET=\"${BACKUP_ROOT}/${STAMP}\"\n"
        "mkdir -p \"${TARGET}\"\n"
        "rsync -aH --delete --link-dest=\"${BACKUP_ROOT}/latest\" \\\n"
        "  --exclude='*.tmp' --exclude='cache/*' \\\n"
        "  /var/lib/app_data/ \"${TARGET}/\"\n"
        "ln -sfn \"${TARGET}\" \"${BACKUP_ROOT}/latest\"\n"
        "find \"${BACKUP_ROOT}\" -maxdepth 1 -type d -name '202*' -mtime +14 -exec rm -rf {} +\n"
        "sha256sum \"${TARGET}/manifest.tsv\" >> /var/log/backup_checksums.log\n"
        "echo \"Completed snapshot ${STAMP} with $(du -sh \"${TARGET}\" | cut -f1)\"\n"
    ),
    # 13. Sports report
    (
        "Down four points with ninety seconds left on the clock, the visiting club abandoned its "
        "cautious zone defense and switched to a full-court trap that immediately forced two "
        "backcourt turnovers. Guard Elena Morales stripped the inbound pass near the sideline, "
        "hesitated just long enough to draw the weak-side forward, and whipped a bounce pass into "
        "the paint for an uncontested layup. On the ensuing possession, the home side burned its "
        "final timeout but still struggled against the length of the trap, settling for a contested "
        "fadeaway from the elbow that grazed the front rim. Morales grabbed the long rebound, "
        "pushed past midfield before the defense could set its feet, and buried a pull-up jumper "
        "from the top of the arc to seal a 78-76 comeback win in front of a stunned capacity crowd."
    ),
    # 14. Historical letter style
    (
        "My dear Clara, We arrived in Trieste late Thursday evening after a tedious crossing from "
        "Ancona during which the wind shifted twice and kept half the passengers below deck. The "
        "inn near the old customhouse is plain enough, though its shutters open onto a narrow lane "
        "where fruit sellers begin stacking crates of figs and lemons long before sunrise. Yesterday "
        "morning I called upon Doctor Bellini at the botanical conservatory with the pressed alpine "
        "specimens from your father's cabinet; he examined the gentians with great excitement and "
        "insisted on comparing them immediately against his own sheets from Styria. He sends his "
        "warmest regards and asks whether you might copy the elevation notes from your brother's "
        "field notebook before the post coach leaves Vienna on Monday next. Yours affectionately, H."
    ),
    # 15. Bug report / GitHub issue
    (
        "Issue #4819: Intermittent UnicodeDecodeError when streaming gzipped NDJSON over HTTP/2\n"
        "Steps to reproduce:\n"
        "1. Start the ingestion worker with `--chunk-bytes=16384 --workers=8` against a feed "
        "containing multi-byte Japanese and emoji strings.\n"
        "2. Throttle network bandwidth to 500 KB/s so TCP packets split mid-codepoint.\n"
        "Observed behavior: Roughly once every 40,000 records, `line_iter()` calls `.decode('utf-8')` "
        "directly on a raw decompressed byte buffer before assembling complete newline-delimited "
        "frames, throwing `UnicodeDecodeError: unexpected end of data` when a 3-byte UTF-8 character "
        "straddles the 16 KB boundary.\n"
        "Expected behavior: Wrap the decompressor in `codecs.getincrementaldecoder('utf-8')()` or "
        "buffer raw bytes up to `b'\\n'` before decoding. Regression introduced in PR #4702."
    ),
    # 16. Classroom lecture transcript
    (
        "All right, before we open the problem set, let's pause and make sure nobody is confusing "
        "correlation with causation on this regression table. Look at column three on the board: "
        "cities with more fire engines dispatched to a blaze also record larger property losses. "
        "Does that mean sending fewer trucks saves buildings? Obviously not! Both variables are "
        "driven by a third unobserved quantity—the initial size of the fire—which acts as a classic "
        "confounder. Whenever you see an observational slope that looks backwards or suspiciously "
        "large, your first instinct should be to draw a quick causal diagram on scratch paper and "
        "ask what upstream factor moves both the treatment and the outcome. Once we control for "
        "fire severity, or better yet find an exogenous delay in arrival time, the sign flips."
    ),
    # 17. Music / concert program note
    (
        "Written during the summer of 1880 in a lakeside villa outside Salzburg, the String Quintet "
        "in G minor opens not with a bold unison statement but with a hesitant, syncopated pulse "
        "passed softly between the two violas. Only after twelve measures does the first violin "
        "enter with a long descending melody that refuses to settle on the home tonic until the "
        "recapitulation. In the central slow movement, the cello takes on the role of a narrator, "
        "singing across its upper tenor register while muted upper strings weave shimmering triplets "
        "overhead. Critics at the premiere found the abrupt harmonic shifts in the finale unsettling, "
        "yet modern listeners often remark on how tightly its four themes interlock—every rhythmic "
        "fragment in the closing fugato grows directly out of that quiet opening viola murmur."
    ),
    # 18. Gardening / horticulture Q&A
    (
        "Q: My potted Meyer lemon tree flowered heavily in March, set dozens of tiny green fruits, "
        "and then dropped almost every single one in May. Did I overwater it?\n"
        "A: Not necessarily—young container citrus routinely sheds excess fruitlets through a "
        "natural self-thinning response called June drop whenever the canopy cannot support all the "
        "fruit it pollinated. Still, check three common indoor stressors before assuming it is "
        "harmless. First, lift the pot: if the mix stays soggy five centimeters down after four "
        "days, root hypoxia will trigger leaf curl and fruit drop together. Second, verify light "
        "intensity—citrus needs at least six hours of direct sun or a strong full-spectrum LED lamp. "
        "Third, feed lightly with a balanced trace-mineral fertilizer containing magnesium and iron."
    ),
    # 19. Financial / quarterly earnings summary
    (
        "Third-quarter revenue rose 11.4% year over year to 428 million dollars, propelled by "
        "stronger renewals in industrial automation software and lower component freight costs across "
        "our European distribution hubs. Gross margin expanded by 180 basis points to 54.2%, while "
        "operating expenses grew 6.1% following planned hiring in embedded firmware engineering. "
        "Free cash flow reached 61 million dollars after capital expenditures of 19 million dollars "
        "for automated test fixtures in the Nagano plant. Management narrowed full-year revenue "
        "guidance to 1.69–1.72 billion dollars, noting that currency headwinds and cautious capital "
        "budgets among automotive suppliers are likely to temper fourth-quarter hardware bookings "
        "even as recurring maintenance subscriptions remain above 94% net dollar retention."
    ),
    # 20. Board game rules explanation
    (
        "During the Market Phase, players act in clockwise order starting with the holder of the "
        "Harbor Master token. On your turn, you must perform exactly one of three actions: (1) buy "
        "up to two spice cubes of the same color from the central dock, paying the coin price shown "
        "beneath the rightmost occupied slot; (2) sell any number of matching cubes from your "
        "warehouse to a single city contract card, immediately scoring the victory points printed "
        "in the laurel banner and sliding the price marker one space left; or (3) pass and collect "
        "two silver coins from the bank. Once every player has passed consecutively, refresh the "
        "dock by drawing three cubes from the cloth bag, advance the monsoon track one notch, and "
        "check whether any ship has crossed the outer reef."
    ),
    # 21. Customer support email
    (
        "Hello Jordan, Thank you for writing in and attaching the photos of the cracked ceramic "
        "carafe from order #88214. I am very sorry your replacement arrived damaged in transit—"
        "that is clearly not the packaging standard we aim for. I have already entered a no-charge "
        "reshipment using double-walled foam inserts via two-day express courier, and you will "
        "receive a fresh tracking link as soon as the warehouse scans the parcel this afternoon. "
        "There is no need to mail the broken glass back; please dispose of it safely. As a small "
        "apology for the delay, I also applied a 15-dollar credit to your account for any future "
        "coffee or filter order. Please reply directly to this message if anything looks off when "
        "the new box reaches your doorstep. Best regards, Naomi, Support Desk."
    ),
    # 22. Architecture / urban planning critique
    (
        "Walking around the newly renovated civic plaza on a bright Saturday afternoon reveals both "
        "the promise and the blind spots of contemporary public-space design. Replacing the four-lane "
        "surface parking lot with permeable granite pavers, sunken rain gardens, and wide timber "
        "benches immediately turned a noisy concrete shortcut into a lively neighborhood gathering "
        "spot. Children darted between the low misting jets while elderly residents shared shaded "
        "tables near the library steps. Yet one glaring flaw becomes obvious by one o'clock: almost "
        "zero overhead canopy covers the central amphitheater, leaving the stone steps scorching "
        "hot throughout August. Until the newly planted zelkova trees mature in ten or fifteen years, "
        "retractable canvas sails or pergolas will be essential if the plaza is to remain usable "
        "outside early morning and dusk."
    ),
    # 23. SQL / data-analysis snippet
    (
        "-- Weekly cohort retention query excluding internal test accounts\n"
        "WITH first_seen AS (\n"
        "    SELECT user_id, DATE_TRUNC('week', MIN(event_ts)) AS cohort_week\n"
        "    FROM analytics.session_events\n"
        "    WHERE is_internal = FALSE AND event_ts >= DATE '2026-01-01'\n"
        "    GROUP BY user_id\n"
        "),\n"
        "weekly_active AS (\n"
        "    SELECT DISTINCT e.user_id, f.cohort_week,\n"
        "           EXTRACT(DAY FROM (DATE_TRUNC('week', e.event_ts) - f.cohort_week)) / 7 AS wk\n"
        "    FROM analytics.session_events e\n"
        "    JOIN first_seen f ON e.user_id = f.user_id\n"
        "    WHERE e.is_internal = FALSE\n"
        ")\n"
        "SELECT cohort_week, wk, COUNT(DISTINCT user_id) AS active_users\n"
        "FROM weekly_active WHERE wk BETWEEN 0 AND 12\n"
        "GROUP BY 1, 2 ORDER BY 1, 2;\n"
    ),
    # 24. Medical patient-facing FAQ (non-technical plain language)
    (
        "Preparing for an Overnight Sleep Study: What to Expect\n"
        "Most patients worry they will be unable to fall asleep in a clinic room while wearing "
        "sensors, yet technicians routinely gather usable diagnostic recordings even when you feel "
        "you tossed and turned all night. On the day of your appointment, skip afternoon caffeine "
        "and naps, wash your hair with plain shampoo without heavy conditioners or oils so scalp "
        "electrodes adhere cleanly, and bring loose two-piece pajamas along with your usual evening "
        "medications unless your physician instructed otherwise. Setup takes roughly forty-five "
        "minutes and is completely painless: elastic belts measure chest and abdominal breathing "
        "effort, a soft finger clip tracks blood oxygen, and small pasted leads monitor eye movement "
        "and leg twitches while you sleep."
    ),
    # 25. Philosophy / ethics discussion
    (
        "When moral philosophers debate the ethics of algorithmic triage, they often discover that "
        "three intuitively appealing fairness criteria cannot all be satisfied simultaneously once "
        "base rates differ across populations. Calibration demands that a predicted risk score of "
        "seventy percent mean the same true probability in every group; equalized false-positive "
        "rates demand that innocent or low-risk individuals face identical error burdens; and "
        "equalized false-negative rates demand symmetrical recall for those genuinely in need. "
        "Because this impossibility result is a matter of elementary arithmetic rather than software "
        "engineering sloppiness, no clever loss function can wish it away. Institutions deploying "
        "scoring models must therefore treat the choice of operating threshold as an explicit "
        "political value judgment open to public scrutiny, not a hidden technical hyperparameter."
    ),
    # 26. Field naturalist logbook
    (
        "Field Log — May 19, 06:10 JST, Kushiro Marsh Boardwalk (East Spur). Overcast, 9 C, light "
        "easterly breeze off the sedge flats. Heard two Siberian rubythroats singing from damp "
        "alder thickets roughly forty meters north of the observation blind; one male hopped onto a "
        "dead willow twig for twenty seconds, showing a vivid scarlet throat bordered crisply in "
        "black before diving back into the reeds. Further out across the open bog, a pair of "
        "red-crowned cranes foraged methodically along a shallow drainage channel, pausing twice to "
        "raise their bills and call in unison when a marsh harrier quartered low over the hummocks. "
        "Water level at marker post 7 reads twelve centimeters higher than last May following heavy "
        "snowmelt in the Akan hills, submerging the lower boardwalk planks."
    ),
    # 27. Short mystery / thriller scene
    (
        "The envelope had no return address, only a smudged purple postmark from Kobe and three "
        "folded receipts stapled together in the wrong chronological order. Detective Sato laid them "
        "flat beneath his desk lamp and immediately noticed the anomaly: the parking stub from the "
        "ferry terminal was stamped 21:14, yet the toll-bridge invoice for the exact same license "
        "plate placed the sedan twenty-eight kilometers inland eleven minutes earlier. Even at "
        "midnight with empty highways, nobody could cover that mountain stretch in eleven minutes "
        "unless one of the timestamps had been altered—or two identical silver vans were running "
        "cloned plates through the prefecture. Sato picked up his red pencil, circled the booth "
        "operator's badge number on the toll slip, and reached for the landline."
    ),
    # 28. DIY bicycle maintenance guide
    (
        "Indexing a Rear Derailleur in Five Minutes: Shift the chain onto the smallest cog in back "
        "and verify that the high-limit screw aligns the upper jockey pulley directly beneath the "
        "outer edge of that cog. While pedaling smoothly in a repair stand, click the shifter once "
        "toward the next larger gear. If the chain hesitates or chatters without climbing cleanly, "
        "turn the barrel adjuster counterclockwise a quarter turn at a time to add cable tension "
        "until the shift snaps crisply. Continue stepping up one gear at a time all the way across "
        "the cassette; if the chain overshoots or hesitates when dropping back down toward smaller "
        "cogs, relieve tension slightly clockwise and inspect the derailleur hanger for bends, "
        "since a crooked hanger makes crisp indexing across both ends of the cassette impossible."
    ),
    # 29. Book blurb / literary commentary
    (
        "Few twentieth-century novelists captured the quiet comedy of bureaucratic ambition as "
        "sharply as Kobo Abe in his mid-career parables. Stripped of conventional melodrama, his "
        "protagonists are clerks, surveyors, and amateur entomologists who cling to notebooks, "
        "schedules, and official receipts even as the physical world around them dissolves into "
        "shifting sand or anonymous concrete corridors. What keeps these stories brisk rather than "
        "claustrophobic is the dry precision of the prose: every absurd predicament is reasoned "
        "through with the calm, step-by-step logic of a municipal ordinance. Reading them sixty years "
        "later in an era of automated dashboards and endless identity verification prompts, one is "
        "struck less by their surrealism than by how accurately they anticipated everyday modern life."
    ),
    # 30. Weather / maritime forecast bulletin
    (
        "Coastal Waters Forecast — Sea of Japan North, issued 05:00 local time. Gale Warning in "
        "effect through 18:00 tonight. A deepening low-pressure center near 42N 136E moving east-"
        "northeast at 25 knots will tighten the pressure gradient across northern Honshu by late "
        "morning. Southwest winds 25 to 30 knots with occasional gusts to 38 knots, shifting "
        "northwest around 15:00 as the cold front clears the peninsula. Combined seas building from "
        "2.5 meters to 4.5 meters with steep short-period wind waves of 7 seconds; visibility dropping "
        "below one nautical mile in passing rain squalls and sleet showers. Small craft operators "
        "are advised to remain in port until swells subside below 2 meters early tomorrow afternoon."
    ),
    # 31. Interview Q&A with a ceramicist
    (
        "Interviewer: People often ask why you still fire a wood-burning climbing kiln twice a year "
        "when electric kilns give you exact digital temperature curves.\n"
        "Potter: Honestly, I use an electric kiln for everyday stoneware mugs because repeatability "
        "pays the studio rent. But wood firing teaches you humility that a controller never will. "
        "For seventy-two hours straight, four of us take turns splitting red pine and stoking the "
        "firebox every five minutes while watching the color of the peepholes turn from dull orange "
        "to blinding white. Fly ash drifts down the chamber and melts naturally onto whichever "
        "shoulder of a vase happens to face the draft, producing pale olive glass where you least "
        "expected it. You give up total control, and in return the kiln signs its own name beside yours."
    ),
    # 32. Formal policy / grant review comment
    (
        "Reviewer 2 Summary: The proposal addresses a timely bottleneck in open-source battery "
        "diagnostics by pairing impedance spectroscopy with low-cost microcontroller sampling, and "
        "the preliminary bench validation on eighteen cylindrical cells is encouraging. Two "
        "methodological weaknesses should be addressed before funding is finalized. First, all "
        "degradation curves in Section 3 come from a single commercial cathode chemistry cycled at "
        "constant 25 C; testing at least one lithium-iron-phosphate batch across 5 C and 40 C is "
        "essential to support the claim of chemistry-agnostic state-of-health estimation. Second, "
        "the budget allocates zero funds for long-term public hosting of the raw time-series archive "
        "despite promising open benchmark availability for five years. Rating: Minor Revision."
    ),
]

assert len(ALT_PASSAGES) == 32, f"Expected 32 ALT_PASSAGES, got {len(ALT_PASSAGES)}"

# ---------------------------------------------------------------------------
# Frozen D_rand_bos Specification (Stdlib random.Random — Platform Independent)
# ---------------------------------------------------------------------------

D_RAND_SEED = 20261215
D_RAND_N_SEQS = 64
SEQ_LEN = 112
D_RAND_SEQ_LEN = SEQ_LEN

# Explicit non-special vocabulary ranges [lo, hi] (inclusive) verified live against HF tokenizers:
# - Pythia (GPT-NeoX BPE): special IDs={0, 1}; >=50254 are GPT-NeoX whitespace/unused tail -> [2, 50253].
# - OLMo-1B-0724-hf (Dolma BPE): special IDs={1, 50279}; pad=50280 -> [2, 50253].
# - OLMo-2-0425-1B (Dolma2 cl100k): special IDs={100257, 100277}; special >=100256 -> [0, 100255].
D_RAND_VOCAB_RANGES: dict[str, tuple[int, int, int]] = {
    # family_key: (sep_id, lo_inclusive, hi_inclusive)
    "gpt_neox": (0, 2, 50253),
    "olmo": (50279, 2, 50253),
    "olmo2": (100257, 0, 100255),
}


def generate_d_rand_bos(model_type: str, n_seqs: int = D_RAND_N_SEQS, seq_len: int = D_RAND_SEQ_LEN) -> list[list[int]]:
    """Deterministically generate IID random-token sequences with sep_id at position 0."""
    if model_type not in D_RAND_VOCAB_RANGES:
        raise ValueError(f"Unsupported model_type={model_type!r}")
    sep_id, lo, hi = D_RAND_VOCAB_RANGES[model_type]
    assert not (lo <= sep_id <= hi), f"sep_id={sep_id} overlaps [{lo}, {hi}]"
    rng = random.Random(D_RAND_SEED)
    rows: list[list[int]] = []
    for _ in range(n_seqs):
        row = [sep_id] + [rng.randint(lo, hi) for _ in range(seq_len - 1)]
        rows.append(row)
    return rows


def sha256_canonical(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_all_input_hashes() -> dict[str, str]:
    out = {
        "CORE_PASSAGES_sha256": sha256_canonical(CORE_PASSAGES),
        "ALT_PASSAGES_sha256": sha256_canonical(ALT_PASSAGES),
    }
    for mtype in ("gpt_neox", "olmo", "olmo2"):
        out[f"D_rand_bos_{mtype}_sha256"] = sha256_canonical(generate_d_rand_bos(mtype))
    return out


if __name__ == "__main__":
    hashes = compute_all_input_hashes()
    print(json.dumps(hashes, indent=2))
    print("CORE word counts min/max:", min(len(p.split()) for p in CORE_PASSAGES), max(len(p.split()) for p in CORE_PASSAGES))
    print("ALT  word counts min/max:", min(len(p.split()) for p in ALT_PASSAGES), max(len(p.split()) for p in ALT_PASSAGES))
