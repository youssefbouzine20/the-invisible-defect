---
title: The Invisible Defect
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# The Invisible Defect · Beyond Reconstruction

ENSA Tétouan · Youssef Bouzine, Omar Jebbari, Rime Khazraoui and Houssam El Mezgueldi

**Inspection** shows stored predictions for 1,725 MVTec AD test images. Select a model row to see its response map. Both VAE scores use the same map. The masks are shown only for evaluation.

**Results** reports the five configurations across 15 categories. Each category has equal weight in the overall quality metrics. The Tesla T4 latency statistics come from the recorded benchmark and do not measure this web page.

**Bottle lab** uses two separately trained autoencoders. Select **Run both on CPU** to recompute the displayed sample or **Open image** for a top-down bottle photo. The first run downloads the model files and WebAssembly runtime. Inference runs inside the browser. The app does not send selected photos to a server. External photos have no verified defect labels. Reflections or a change of background can trigger an alert.

[Source project and report](https://github.com/youssefbouzine20/the-invisible-defect)

## Data and software credits

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) © 2019 MVTec Software GmbH.
The original test images, thumbnails and derived visualizations including mask outlines are shared for noncommercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [dataset license](dataset-license.txt). Thumbnails are resized, masks are outlined, and maps are colorized separately for display.

Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger. [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_Detection_CVPR_2019_paper.html). CVPR 2019.

ONNX Runtime Web 1.23.2 © Microsoft Corporation. [MIT license](runtime/LICENSE) and [third-party notices](runtime/ThirdPartyNotices.txt).
