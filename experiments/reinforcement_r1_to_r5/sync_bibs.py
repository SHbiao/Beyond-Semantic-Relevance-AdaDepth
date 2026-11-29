"""Copy original verified references.bib and append newly verified entries for both manuscripts."""
from pathlib import Path

src_bib = Path(r"d:\工作文件\学术\Event_Linking\0.ESWA\000\latex包\references.bib").read_text(encoding="utf-8")

new_shared = """

@inproceedings{zhao2021calibrate,
  author    = {Tony Z. Zhao and Eric Wallace and Shi Feng and Dan Klein and Sameer Singh},
  title     = {Calibrate Before Use: Improving Few-Shot Performance of Language Models},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {139},
  pages     = {12697--12706},
  year      = {2021}
}

@inproceedings{holtzman2021surface,
  author    = {Ari Holtzman and Peter West and Vered Shwartz and Yejin Choi and Luke Zettlemoyer},
  title     = {Surface Form Competition: Why the Highest Probability Answer Isn't Always Right},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  pages     = {7038--7051},
  year      = {2021},
  publisher = {Association for Computational Linguistics}
}

@inproceedings{deng2012hedging,
  author    = {Jia Deng and Jonathan Krause and Alexander C. Berg and Li Fei-Fei},
  title     = {Hedging Your Bets: Optimizing Accuracy-Specificity Trade-offs in Large Scale Visual Recognition},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  pages     = {3450--3457},
  year      = {2012}
}

@inproceedings{geifman2017selective,
  author    = {Yonatan Geifman and Ran El-Yaniv},
  title     = {Selective Classification for Deep Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {4878--4887},
  year      = {2017}
}

@inproceedings{deyoung2020eraser,
  author    = {Jay DeYoung and Sarthak Jain and Nazneen Fatema Rajani and Eric Lehman and Caiming Xiong and Richard Socher and Byron C. Wallace},
  title     = {{ERASER}: A Benchmark to Evaluate Rationalized {NLP} Models},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics},
  pages     = {4443--4458},
  year      = {2020},
  publisher = {Association for Computational Linguistics}
}

@misc{qwen2024qwen25,
  author        = {{Qwen Team}},
  title         = {Qwen2.5 Technical Report},
  year          = {2024},
  eprint        = {2412.15115},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}

@misc{microsoft2025phi4mini,
  author        = {{Microsoft}},
  title         = {Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-{LoRA}s},
  year          = {2025},
  eprint        = {2503.01743},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
"""

gahel_prior = """
@misc{zhou2026gahel,
  author        = {Shengqi Zhou and Zhigang Liu and Wenxiang Zhu and Zhentao Cang},
  title         = {{GA-HEL}: A Knowledge-Driven Expert System for Open-Set, Granularity-Aware Hierarchical Event Linking in Social Media},
  year          = {2026},
  eprint        = {2611.16194},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
"""

Path(r"d:\工作文件\学术\Event_Linking\0.旗舰版\references.bib").write_text(src_bib + new_shared, encoding="utf-8")
Path(r"d:\工作文件\学术\Event_Linking\0.旗舰单飞版\references.bib").write_text(src_bib + new_shared + gahel_prior, encoding="utf-8")
print("Wrote expanded references.bib to both 0.旗舰版 and 0.旗舰单飞版.")
