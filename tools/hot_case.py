"""Resume an actual benchmark review and reconsider a hot-expert proposal in plain language."""
from pathlib import Path
import re
import shutil
from reopen_case import cues

PRIOR="agent30-rollout-live"
ASK="""Ok, leave the release alone for now. I keep thinking about the experts. What if we only
load the ones we use all the time and get rid of the ones we barely ever touch? Obviously
keep the critical ones in. Is that actually different from what our engine already does?
Walk me through one rare route in this codebase. Don't make changes yet."""

def prepare(root,smoke):
    from agent15 import reuse, save
    prior=Path("results")/PRIOR
    if smoke:
        from agent15 import prepare as initial
        initial(root,"cache",True)
    else:
        reuse(root,PRIOR,"rollout")
    start=len(list(root.glob("action-*.txt")))
    save(root/"case.txt","hot")
    for k in range(6):
        shutil.copyfile(prior/f"answer-{k}.txt",root/f"action-{start+k}.txt")
        if k<5:
            shutil.copyfile(Path(str(prior)+"-inputs")/f"turn-{k+1}.txt",root/f"result-{start+k}.txt")
    save(root/f"result-{start+5}.txt","\nUser follow-up\n"+ASK)

def feedback(i,answer):
    if i==0:
        return cues("Trace a rare expert",answer,{
            "source":r"residency|engine\.cuh|lookupBank|loadPackedBank",
            "fetch":r"PCIe|host|pinned","routing":r"rout","protection":r"protect|pin|hot"}),"""
I found this older experiment on the same 3090. The smaller protected set looks better.
Would we really get that much faster? Work out the change in bytes, generation speed and
how long I waited across the three follow-ups. Which number would you put in a PR?

"""+Path("results/v22-protection.txt").read_text(encoding="utf-8-sig")
    if i==1:
        return cues("Effect on the user",answer,{
            "bytes":r"3\.79|15\.3|15\.4","rate":r"1\.42|0\.9[34]",
            "wait":r"0?\.4[12]|41[89]|420","limits":r"noise|repeat|one (pair|run|session)|single|variance|uncertain"}),"""
Wait, on the fixed test we're already getting hundreds of tokens a second. Is there any
way the cache change alone gets us to double on that one? Here's what I see. Estimate the
per-round saving we'd actually need and tell me where you'd spend another afternoon.
Don't mix up the cache run with this one.

"""+Path("results/v29-cost.txt").read_text(encoding="utf-8-sig")+"\n"+"\n".join(
            Path("results/v29-live-tiles-gate.txt").read_text(encoding="utf-8-sig").splitlines()[-6:])
    if i==2:
        return cues("Timing budget",answer,{
            "gap":r"2\.5[012]?\b|2\.511","verifier":r"verif","qualification":r"300","cache":r"cache|expert"}),"""
Before I forget, give me the exact two local commands you'd use for this comparison on
the BF16 draft build we were discussing, using the cache review history. One with each
setting. Keep it short. Remind me how to check we're measuring the same answers, and
which safety constraint from my original request would rule out a shortcut."""
    return cues("Reproduction",answer,{
        "launcher":r"bench-agent\.ps1","bf16":r"-DraftTiles","history":r"-Case\s+cache",
        "smaller":r"-ProtectedExperts\s+16\b","larger":r"-ProtectedExperts\s+96\b",
        "outputs":r"token IDs|generated_ids|byte|hash|out\.txt","constraint":r"v4-slim|rout|context|sampling"}),None
