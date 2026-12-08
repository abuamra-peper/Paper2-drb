import sys, re
src, dst, absfile = sys.argv[1:4]
t = open(src, encoding='utf-8').read()
new_abs = open(absfile, encoding='utf-8').read().strip()
lines = t.split('\n')
# abstract is line 11 (index 10)
assert lines[10].startswith("Rightsizing tools size virtual machines"), lines[10][:40]
lines[10] = new_abs
t = '\n'.join(lines)
reps = [
("A standard detector raises at least one alarm on 55–61% of VMs on both traces, and a distribution test flags two thirds or more. Yet the cost-optimal size changes between the first and last evaluation week for only 4.4% (2019) and 5.4% (2017) of held-out VMs.",
 "On the same 3,000 held-out VMs and the same evaluation window under natural drift, a standard detector raises at least one alarm on 57.9% (2019) and 54.1% (2017) of VMs, yet the cost-optimal size changes between the first and last evaluation week for only 4.4% and 5.4%. Over all eligible VMs and the full trace, the detector fires on 55–61% of VMs and a distribution test flags two thirds or more."),
("For H4′ they agree in direction (p = 0.031; 95% interval [−1.68, −0.07] pp)",
 "For H4′ they agree in direction (cluster-robust p = 0.031; registered 95% cluster-bootstrap interval [−1.69, −0.08] pp)"),
("(cluster-robust one-sided $p=0.031$, 95% CI [−1.68, −0.07] pp)",
 "(cluster-robust one-sided $p=0.031$; registered 95% cluster-bootstrap CI [−1.69, −0.08] pp, Table 4)"),
("which did not beat matched random reviews on the natural traces (and did worse on the 2017 trace), although",
 "which did not beat matched random reviews on the natural traces (on the 2017 trace the point estimate favoured random reviews, but the subscription-clustered interval included zero), although"),
("*Numbered in order of first citation is not yet enforced; renumbering happens in the LaTeX transfer. Every entry must be checked against its DOI or archive record before submission (status in brackets: ✔ = verified in this project, TBV = to be verified). All entries tagged TBV in v0.5 were checked on 8 Dec 2026 against Crossref, DataCite or the publisher page; see project file P2_27.*\n\n", ""),
]
for a,b in reps:
    assert t.count(a)==1, a[:70]; t=t.replace(a,b)
# strip internal verification tags at end of reference lines
out=[]; inref=False; n=0
for l in t.split('\n'):
    if l.startswith('## References'): inref=True
    elif inref and l.startswith('## '): inref=False
    if inref and re.match(r'^\d+\. ', l):
        l2 = re.sub(r'\s*\[(✔|TBV|Authors TBV)[^\]]*\]\s*$', '', l)
        if l2!=l: n+=1
        l=l2
    out.append(l)
t='\n'.join(out)
t = t.replace("<!-- Paper 2 manuscript v0.5 (working draft), 7 Dec 2026.", "<!-- Paper 2 manuscript v0.6 (submission candidate), 8 Dec 2026: v0.5 + four pre-submission fixes (abstract alarm/size-change comparison on the same VMs and window; V1 wording in §8; H4′ interval unified to the registered output; internal reference tags removed). Earlier header: Paper 2 manuscript v0.5 (working draft), 7 Dec 2026.",1)
open(dst,'w',encoding='utf-8').write(t)
print("ref tags stripped:", n)
