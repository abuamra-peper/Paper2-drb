import sys, re
src, dst = sys.argv[1], sys.argv[2]
t = open(src, encoding='utf-8').read()
V = "[✔ 08 Dec 2026]"
reps = [
# in-text
("[21] [TBV: details verified only from the Zenodo artifact; the paper has not been located]",
 "[21] (details taken from their evaluation artifact; the accompanying paper had not been published at the time of writing)"),
("Karakaya et al. [21] describe pre-registered live Kubernetes experiments [TBV].",
 "The evaluation artifact of Karakaya et al. [21] describes pre-registered live Kubernetes experiments."),
("(in the spirit of provider rightsizing advisors [TBV: cite Azure Advisor / AWS Compute Optimizer documentation])",
 "(in the spirit of provider rightsizing advisors, e.g. Azure Advisor, which by default sizes VMs from the 95th percentile of CPU over the last 7 days [37])"),
# list header
("(status in brackets: ✔ = verified in this project, TBV = to be verified).*",
 "(status in brackets: ✔ = verified in this project, TBV = to be verified). All entries tagged TBV in v0.5 were checked on 8 Dec 2026 against Crossref, DataCite or the publisher page; see project file P2_27.*"),
]
refs = {
1: "1. Cortez, E., Bonde, A., Muzio, A., Russinovich, M., Fontoura, M., Bianchini, R.: Resource Central: Understanding and predicting workloads for improved resource management in large cloud platforms. In: Proc. 26th Symposium on Operating Systems Principles (SOSP '17), pp. 153–167. ACM (2017). https://doi.org/10.1145/3132747.3132772 "+V,
3: "3. Gibbs, I., Candès, E.: Adaptive conformal inference under distribution shift. In: Advances in Neural Information Processing Systems 34 (NeurIPS 2021), pp. 1660–1672 (2021). https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html "+V,
4: "4. Bifet, A., Gavaldà, R.: Learning from time-changing data with adaptive windowing. In: Proc. 2007 SIAM International Conference on Data Mining (SDM), pp. 443–448 (2007). https://doi.org/10.1137/1.9781611972771.42 "+V,
5: "5. Montiel, J., Halford, M., Mastelini, S.M., Bolmier, G., Sourty, R., Vaysse, R., Zouitine, A., Gomes, H.M., Read, J., Abdessalem, T., Bifet, A.: River: machine learning for streaming data in Python. Journal of Machine Learning Research 22(110), 1–8 (2021). https://jmlr.org/papers/v22/20-1380.html "+V,
6: "6. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y.: LightGBM: A highly efficient gradient boosting decision tree. In: Advances in Neural Information Processing Systems 30 (NIPS 2017), pp. 3146–3154 (2017). https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf "+V,
18: "18. Christofidi, G., Doudali, T.D.: Do predictors for resource overcommitment even predict? In: Proc. 4th Workshop on Machine Learning and Systems (EuroMLSys '24), pp. 153–160. ACM (2024). https://doi.org/10.1145/3642970.3655838 "+V,
19: "19. Christofidi, G., Papaioannou, K., Doudali, T.D.: Is machine learning necessary for cloud resource usage forecasting? In: Proc. 2023 ACM Symposium on Cloud Computing (SoCC '23), pp. 544–554. ACM (2023). https://doi.org/10.1145/3620678.3624790 "+V,
20: "20. Toner, W., Lee, T.L., Joosen, A., Singh, R., Asenov, M.: Performance of zero-shot time series foundation models on cloud data. In: Proc. \"I Can't Believe It's Not Better: Challenges in Applied Deep Learning\" Workshop at ICLR 2025. Proceedings of Machine Learning Research 296, pp. 1–12 (2025). https://proceedings.mlr.press/v296/toner25a.html "+V,
21: "21. Karakaya, A., Şengül, E., Kaplan, A.: Calibrated risk statements for Kubernetes vertical autoscaling: Evaluation artifact and processed live data (v1.2.0). Zenodo (2026). https://doi.org/10.5281/zenodo.24114279 [✔ artifact, DataCite 08 Dec 2026; the accompanying paper (\"Calibrated risk for Kubernetes vertical autoscaling: Conformal admission and leak gates in a layered safety pipeline\") is a journal submission and is not published or preprinted as of 08 Dec 2026]",
25: "25. Cho, C.-H.: FinOps-aware budget-constrained optimization for cloud resource management. Applied Sciences 16(7), 3302 (2026). https://doi.org/10.3390/app16073302 "+V,
27: "27. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., Bouchachia, A.: A survey on concept drift adaptation. ACM Computing Surveys 46(4), 44:1–44:37 (2014). https://doi.org/10.1145/2523813 "+V,
28: "28. Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., Zhang, G.: Learning under concept drift: A review. IEEE Transactions on Knowledge and Data Engineering 31(12), 2346–2363 (2019). https://doi.org/10.1109/TKDE.2018.2876857 "+V,
30: "30. Elmachtoub, A.N., Grigas, P.: Smart \"predict, then optimize\". Management Science 68(1), 9–26 (2022). https://doi.org/10.1287/mnsc.2020.3922 "+V,
31: "31. Koenker, R., Bassett, G., Jr.: Regression quantiles. Econometrica 46(1), 33–50 (1978). https://doi.org/10.2307/1913643 "+V,
32: "32. Zaffran, M., Féron, O., Goude, Y., Josse, J., Dieuleveut, A.: Adaptive conformal predictions for time series. In: Proc. 39th International Conference on Machine Learning (ICML 2022). Proceedings of Machine Learning Research 162, pp. 25834–25866 (2022). https://proceedings.mlr.press/v162/zaffran22a.html "+V,
33: "33. Angelopoulos, A.N., Candès, E., Tibshirani, R.J.: Conformal PID control for time series prediction. In: Advances in Neural Information Processing Systems 36 (NeurIPS 2023), pp. 23047–23074 (2023). https://doi.org/10.52202/075280-1000 "+V,
34: "34. Nosek, B.A., Ebersole, C.R., DeHaven, A.C., Mellor, D.T.: The preregistration revolution. Proceedings of the National Academy of Sciences 115(11), 2600–2606 (2018). https://doi.org/10.1073/pnas.1708274114 "+V,
36: "36. Cameron, A.C., Miller, D.L.: A practitioner's guide to cluster-robust inference. Journal of Human Resources 50(2), 317–372 (2015). https://doi.org/10.3368/jhr.50.2.317 "+V,
}
for a,b in reps:
    assert t.count(a)==1, a[:60]; t=t.replace(a,b)
lines = t.split('\n')
for n,new in refs.items():
    idx=[i for i,l in enumerate(lines) if l.startswith(f"{n}. ") and i>680]
    assert len(idx)==1,(n,idx); lines[idx[0]]=new
i36=[i for i,l in enumerate(lines) if l.startswith("36. ") and i>680][0]
lines.insert(i36+1, "37. Microsoft: Optimize virtual machine (VM) or virtual machine scale set (VMSS) spend by resizing or shutting down underutilized instances. Azure Advisor documentation, Microsoft Learn (updated 18 Feb 2026). https://learn.microsoft.com/azure/advisor/advisor-cost-recommendations (accessed 8 Dec 2026) [✔ 08 Dec 2026]")
t='\n'.join(lines)
open(dst,'w',encoding='utf-8').write(t)
