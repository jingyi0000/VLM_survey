## Awesome Vision-Language Models [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

A curated collection of **Vision-Language Models (VLMs)**: models that jointly process visual and textual inputs. We take a broad view of VLMs and organize them into three families by what they output:

| Family | Input | Output | Examples |
|---|---|---|---|
| [CLIP-style VLMs](#clip-style-vlms) | image + text | aligned embeddings | CLIP, ALIGN, SigLIP, GLIP |
| [Multimodal LLMs](#multimodal-large-language-models-mllms) | image / video + text | text (incl. boxes, masks) | LLaVA, Qwen-VL, InternVL |
| [Vision-Language-Action Models](#vision-language-action-models-vlas) | image + instruction | robot actions | RT-2, OpenVLA, π0 |

This repository originally accompanied our survey **Vision-Language Models for Vision Tasks: A Survey** [[Paper](https://arxiv.org/abs/2304.00685)], *IEEE TPAMI, 2024*. As VLMs have since evolved into several lines of research, such as multimodal LLMs and vision-language-action models, we extend the repository beyond the scope of the survey and reorganize it accordingly.

🤩 Our paper is selected into **TPAMI Top 50 Popular Paper List** !!

[![arXiv](https://img.shields.io/badge/arXiv-2304.00685-b31b1b.svg)](https://arxiv.org/abs/2304.00685)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://GitHub.com/Naereen/StrapDown.js/graphs/commit-activity)
[![PR's Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat)](http://makeapullrequest.com)

*Feel free to pull requests or contact us if you find any related papers that are not included here.*

The process to submit a pull request is as follows:
- a. Fork the project into your own repository.
- b. Add the Title, Paper link, Conference, Project/Code link to the matching section of `README.md` using the following format:
```
  |[Title](Paper Link)|Conference|[Code/Project](Code/Project link)|
```
- c. Submit the pull request to this branch.

**We plan to update the arXiv version of our survey paper soon. If your paper is missing from this repository, feel free to contact us or open an issue!**

## 🔥 News

📅 Last update on 2026/12/28

* **[2026/12]** We broaden the scope of this repository from CLIP-style VLMs to **Multimodal LLMs** and **Vision-Language-Action models**, and reorganize all papers accordingly.
* **[2025/10]** Check out our collection on agentic MLLMs: [Awesome-Agentic-MLLMs](https://github.com/HJYao00/Awesome-Agentic-MLLMs) [![arXiv](https://img.shields.io/badge/arXiv-2510.10991-b31b1b.svg)](https://arxiv.org/abs/2510.10991)

## Citation
If you find our work useful in your research, please consider citing:
```
@article{zhang2024vision,
  title={Vision-language models for vision tasks: A survey},
  author={Zhang, Jingyi and Huang, Jiaxing and Jin, Sheng and Lu, Shijian},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2024},
  publisher={IEEE}
}
```

## Menu
- [Datasets & Benchmarks](#datasets--benchmarks)
  - [Datasets for CLIP-style VLM Pre-training](#datasets-for-clip-style-vlm-pre-training)
  - [Datasets for MLLM Training](#datasets-for-mllm-training)
  - [Datasets for VLA Training](#datasets-for-vla-training)
  - [Benchmarks for CLIP-style VLMs](#benchmarks-for-clip-style-vlms)
  - [Benchmarks for MLLMs](#benchmarks-for-mllms)
  - [Benchmarks for VLAs](#benchmarks-for-vlas)
- [CLIP-style VLMs](#clip-style-vlms)
  - [Pre-training](#pre-training)
    - [Pre-training with Contrastive Objective](#pre-training-with-contrastive-objective)
    - [Pre-training with Generative Objective](#pre-training-with-generative-objective)
    - [Pre-training with Alignment Objective](#pre-training-with-alignment-objective)
  - [Transfer Learning](#transfer-learning)
    - [Transfer with Prompt Tuning](#transfer-with-prompt-tuning)
    - [Transfer with Feature Adapter](#transfer-with-feature-adapter)
    - [Transfer with Other Methods](#transfer-with-other-methods)
  - [Knowledge Distillation](#knowledge-distillation)
    - [Knowledge Distillation for Object Detection](#knowledge-distillation-for-object-detection)
    - [Knowledge Distillation for Semantic Segmentation](#knowledge-distillation-for-semantic-segmentation)
    - [Knowledge Distillation for Other Tasks](#knowledge-distillation-for-other-tasks)
- [Multimodal Large Language Models (MLLMs)](#multimodal-large-language-models-mllms)
  - [MLLM Architectures and Training](#mllm-architectures-and-training)
  - [MLLM Alignment and Reasoning](#mllm-alignment-and-reasoning)
  - [MLLMs for Vision Tasks](#mllms-for-vision-tasks)
  - [Video MLLMs](#video-mllms)
  - [Efficient MLLMs](#efficient-mllms)
- [Vision-Language-Action Models (VLAs)](#vision-language-action-models-vlas)
  - [VLA Architectures](#vla-architectures)
  - [VLA Training and Action Representation](#vla-training-and-action-representation)
  - [Embodied Reasoning and Planning](#embodied-reasoning-and-planning)
- [Emerging Topics](#emerging-topics)
  - [Agentic MLLMs](#agentic-mllms)
  - [Unified Understanding and Generation](#unified-understanding-and-generation)
  - [Vision-Language World Models](#vision-language-world-models)
  - [VLMs and Synthetic Data](#vlms-and-synthetic-data)

## Datasets & Benchmarks

### Datasets for CLIP-style VLM Pre-training

| Dataset                                             |  Year  |     Num of Image-Text Paris     |     Language     | Project |                                  
|-----------------------------------------------------|:------:|:-------------------------------:|:----------------:|:------------:|
|[SBU Caption](https://proceedings.neurips.cc/paper_files/paper/2011/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf)|2011|1M|English|[Project](https://www.cs.rice.edu/~vo9/sbucaptions/)|
|[COCO Caption](https://arxiv.org/pdf/1504.00325v2.pdf)|2016|1.5M|English|[Project](https://github.com/tylin/coco-caption)|
|[Yahoo Flickr Creative Commons 100 Million](https://arxiv.org/pdf/1503.01817v2.pdf)|2016|100M|English|[Project](http://projects.dfki.uni-kl.de/yfcc100m/)|
|[Visual Genome](https://arxiv.org/pdf/1602.07332v1.pdf)|2017|5.4M|English|[Project](http://visualgenome.org/)|
|[Conceptual Captions 3M](https://aclanthology.org/P18-1238.pdf)|2018|3.3M|English|[Project](https://ai.google.com/research/ConceptualCaptions/)|
|[Localized Narratives](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123500630.pdf)|2020|0.87M|English|[Project](https://google.github.io/localized-narratives/)|
|[Conceptual 12M](https://openaccess.thecvf.com/content/CVPR2021/papers/Changpinyo_Conceptual_12M_Pushing_Web-Scale_Image-Text_Pre-Training_To_Recognize_Long-Tail_Visual_CVPR_2021_paper.pdf)|2021|12M|English|[Project](https://github.com/google-research-datasets/conceptual-12m)|
|[Wikipedia-based Image Text](https://arxiv.org/pdf/2103.01913v2.pdf)|2021|37.6M|108 Languages|[Project](https://github.com/google-research-datasets/wit)|
|[Red Caps](https://arxiv.org/pdf/2111.11431v1.pdf)|2021|12M|English|[Project](https://redcaps.xyz/)|
|[LAION400M](https://arxiv.org/pdf/2111.02114v1.pdf)|2021|400M|English|[Project](https://laion.ai/blog/laion-400-open-dataset/)|
|[LAION5B](https://arxiv.org/pdf/2210.08402.pdf)|2022|5B|Over 100 Languages|[Project](https://laion.ai/blog/laion-5b/)|
|[WuKong](https://arxiv.org/pdf/2202.06767.pdf)|2022|100M|Chinese|[Project](https://wukong-dataset.github.io/wukong-dataset/)|
|[CLIP](https://arxiv.org/pdf/2103.00020.pdf)|2021|400M|English|-|
|[ALIGN](https://arxiv.org/pdf/2102.05918.pdf)|2021|1.8B|English|-|
|[FILIP](https://arxiv.org/pdf/2111.07783.pdf)|2021|300M|English|-|
|[WebLI](https://arxiv.org/pdf/2209.06794.pdf)|2022|12B|English|-|

### Datasets for MLLM Training

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Multimodal C4: An Open, Billion-scale Corpus of Images Interleaved with Text](https://arxiv.org/abs/2304.06939)|NeurIPS 2023|[Code](https://github.com/allenai/mmc4)|
|[OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents](https://arxiv.org/abs/2306.16527)|NeurIPS 2023|[Project](https://huggingface.co/datasets/HuggingFaceM4/OBELICS)|
|[M³IT: A Large-Scale Dataset towards Multi-Modal Multilingual Instruction Tuning](https://arxiv.org/abs/2306.04387)|arXiv 2023|-|
|[SVIT: Scaling up Visual Instruction Tuning](https://arxiv.org/abs/2307.04087)|arXiv 2023|[Code](https://github.com/baai-dcai/visual-instruction-tuning)|
|[LVIS-Instruct4V: To See is to Believe: Prompting GPT-4V for Better Visual Instruction Tuning](https://arxiv.org/abs/2311.07574)|arXiv 2023|[Code](https://github.com/x2fd/lvis-instruct4v)|
|[ShareGPT4V: Improving Large Multi-Modal Models with Better Captions](https://arxiv.org/abs/2311.12793)|ECCV 2024|[Project](https://sharegpt4v.github.io/)|
|[Vision-Flan: Scaling Human-Labeled Tasks in Visual Instruction Tuning](https://arxiv.org/abs/2402.11690)|ACL Findings 2024|-|
|[ALLaVA: Harnessing GPT4V-Synthesized Data for Lite Vision-Language Models](https://arxiv.org/abs/2402.11684)|arXiv 2024|[Code](https://github.com/freedomintelligence/allava)|
|[MINT-1T: Scaling Open-Source Multimodal Data by 10x: A Multimodal Dataset with One Trillion Tokens](https://arxiv.org/abs/2406.11271)|NeurIPS 2024|[Code](https://github.com/mlfoundations/mint-1t)|
|[ShareGPT4Video: Improving Video Understanding and Generation with Better Captions](https://arxiv.org/abs/2406.04325)|NeurIPS 2024|[Code](https://github.com/ShareGPT4Omni/ShareGPT4Video)|
|[Infinity-MM: Scaling Multimodal Performance with Large-Scale and High-Quality Instruction Data](https://arxiv.org/abs/2410.18558)|arXiv 2024|-|
|[DenseFusion-1M: Merging Vision Experts for Comprehensive Multimodal Perception](https://arxiv.org/abs/2407.08303)|NeurIPS 2024|[Code](https://github.com/baaivision/densefusion)|
|[OmniCorpus: A Unified Multimodal Corpus of 10 Billion-Level Images Interleaved with Text](https://arxiv.org/abs/2406.08418)|ICLR 2025|[Code](https://github.com/opengvlab/omnicorpus)|
|[MAmmoTH-VL: Eliciting Multimodal Reasoning with Instruction Tuning at Scale](https://arxiv.org/abs/2412.05237)|ACL 2025|[Code](https://github.com/mammoth-vl/mammoth-vl)|
|[Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models](https://arxiv.org/abs/2409.17146)|CVPR 2025|[Code](https://github.com/allenai/molmo)|

### Datasets for VLA Training

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[RoboNet: Large-Scale Multi-Robot Learning](https://arxiv.org/abs/1910.11215)|CoRL 2019|-|
|[BC-Z: Zero-Shot Task Generalization with Robotic Imitation Learning](https://arxiv.org/abs/2202.02005)|CoRL 2021|-|
|[Bridge Data: Boosting Generalization of Robotic Skills with Cross-Domain Datasets](https://arxiv.org/abs/2109.13396)|RSS 2022|-|
|[Ego4D: Around the World in 3,000 Hours of Egocentric Video](https://arxiv.org/abs/2110.07058)|CVPR 2022|-|
|[BridgeData V2: A Dataset for Robot Learning at Scale](https://arxiv.org/abs/2308.12952)|CoRL 2023|[Project](https://rail-berkeley.github.io/bridgedata/)|
|[MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations](https://arxiv.org/abs/2310.17596)|CoRL 2023|-|
|[Language-Table: Interactive Language: Talking to Robots in Real Time](https://arxiv.org/abs/2210.06407)|RA-L 2023|[Code](https://github.com/google-research/language-table)|
|[Open X-Embodiment: Robotic Learning Datasets and RT-X Models](https://arxiv.org/abs/2310.08864)|ICRA 2024|[Project](https://robotics-transformer-x.github.io/)|
|[DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](https://arxiv.org/abs/2403.12945)|RSS 2024|[Project](https://droid-dataset.github.io/)|
|[RH20T: A Comprehensive Robotic Dataset for Learning Diverse Skills in One-Shot](https://arxiv.org/abs/2307.00595)|ICRA 2024|-|
|[RoboAgent: Generalization and Efficiency in Robot Manipulation via Semantic Augmentations and Action Chunking](https://arxiv.org/abs/2309.01918)|ICRA 2024|-|
|[RoboVQA: Multimodal Long-Horizon Reasoning for Robotics](https://arxiv.org/abs/2311.00899)|ICRA 2024|[Project](https://robovqa.github.io/)|
|[AgiBot World Colosseo: A Large-scale Manipulation Platform for Scalable and Intelligent Embodied Systems](https://arxiv.org/abs/2503.06669)|IROS 2025|-|
|[RoboMIND: Benchmark on Multi-embodiment Intelligence Normative Data for Robot Manipulation](https://arxiv.org/abs/2412.13877)|RSS 2025|-|
|[DexMimicGen: Automated Data Generation for Bimanual Dexterous Manipulation via Imitation Learning](https://arxiv.org/abs/2410.24185)|ICRA 2025|-|

### Benchmarks for CLIP-style VLMs

#### Image Classification

| Dataset                                             |  Year  | Classes | Training | Testing |Evaluation Metric| Project|                                  
|-----------------------------------------------------|:------:|:-------:|:--------:|:-------:|:------:|:-----------:|
|MNIST|1998|10|60,000|10,000|Accuracy|[Project](http://yann.lecun.com/exdb/mnist/)|
|Caltech-101|2004|102|3,060|6,085|Mean Per Class|[Project](https://data.caltech.edu/records/mzrjq-6wc02)|
|PASCAL VOC 2007|2007|20|5,011|4,952|11-point mAP|[Project](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/)|
|Oxford 102 Flowers|2008|102|2,040|6,149|Mean Per Class|[Project](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)|
|CIFAR-10|2009|10|50,000|10,000|Accuracy|[Project](https://www.cs.toronto.edu/~kriz/cifar.html)|
|CIFAR-100|2009|100|50,000|10,000|Accuracy|[Project](https://www.cs.toronto.edu/~kriz/cifar.html)|
|ImageNet-1k|2009|1000|1,281,167|50,000|Accuracy|[Project](https://www.image-net.org/)|
|SUN397|2010|397|19,850|19,850|Accuracy|[Project](https://vision.princeton.edu/projects/2010/SUN/)|
|SVHN|2011|10|73,257|26,032|Accuracy|[Project](http://ufldl.stanford.edu/housenumbers/)|
|STL-10|2011|10|1,000|8,000|Accuracy|[Project](https://cs.stanford.edu/~acoates/stl10/)|
|GTSRB|2011|43|26,640|12,630|Accuracy|[Project](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)|
|KITTI Distance|2012|4|6,770|711|Accuracy|[Project](https://github.com/harshilpatel312/KITTI-distance-estimation)|
|IIIT5k|2012|36|2,000|3,000|Accuracy|[Project](https://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-5k-word-dataset)|
|Oxford-IIIT PETS|2012|37|3,680|3,669|Mean Per Class|[Project](https://www.robots.ox.ac.uk/~vgg/data/pets/)|
|Stanford Cars|2013|196|8,144|8,041|Accuracy|[Project](http://ai.stanford.edu/~jkrause/cars/car_dataset.html)|
|FGVC Aircraft|2013|100|6,667|3,333|Mean Per Class|[Project](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/)|
|Facial Emotion|2013|8|32,140|3,574|Accuracy|[Project](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/data)|
|Rendered SST2|2013|2|7,792|1,821|Accuracy|[Project](https://github.com/openai/CLIP/blob/main/data/rendered-sst2.md)|
|Describable Textures|2014|47|3,760|1,880|Accuracy|[Project](https://www.robots.ox.ac.uk/~vgg/data/dtd/)|
|Food-101|2014|101|75,750|25,250|Accuracy|[Project](https://www.kaggle.com/datasets/dansbecker/food-101)|
|Birdsnap|2014|500|42,283|2,149|Accuracy|[Project](https://thomasberg.org/)|
|RESISC45|2017|45|3,150|25,200|Accuracy|[Project](https://pan.baidu.com/s/1mifR6tU?_at_=1679281159364#list/path=%2F)|
|CLEVR Counts|2017|8|2,000|500|Accuracy|[Project](https://cs.stanford.edu/people/jcjohns/clevr/)|
|PatchCamelyon|2018|2|294,912|32,768|Accuracy|[Project](https://github.com/basveeling/pcam)|
|EuroSAT|2019|10|10,000|5,000|Accuracy|[Project](https://github.com/phelber/eurosat)|
|Hateful Memes|2020|2|8,500|500|ROC AUC|[Project](https://ai.facebook.com/blog/hateful-memes-challenge-and-data-set/)|
|Country211|2021|211|43,200|21,100|Accuracy|[Project](https://github.com/openai/CLIP/blob/main/data/country211.md)|

#### Image-Text Retrieval

| Dataset                                             |  Year  | Classes | Training | Testing |Evaluation Metric| Project|                                  
|-----------------------------------------------------|:------:|:-------:|:--------:|:-------:|:------:|:-----------:|
|Flickr30k|2014|-|31,783|-|Recall|[Project](https://shannon.cs.illinois.edu/DenotationGraph/)
|COCO Caption|2015|-|82,783|5,000|Recall|[Project](https://github.com/tylin/coco-caption)


#### Action Recognition

| Dataset                                             |  Year  | Classes | Training | Testing |Evaluation Metric| Project|                                  
|-----------------------------------------------------|:------:|:-------:|:--------:|:-------:|:------:|:-----------:|
|UCF101|2012|101|9,537|1,794|Accuracy|[Project](https://www.crcv.ucf.edu/data/UCF101.php)|
|Kinetics700|2019|700|494,801|31,669|Mean (top1, top5)|[Project](https://www.deepmind.com/open-source/kinetics)|
|RareAct|2020|122|7,607|-|mWAP, mSAP|[Project](https://github.com/antoine77340/RareAct)|

#### Object Detection

| Dataset                                             |  Year  | Classes | Training | Testing |Evaluation Metric| Project|                                  
|-----------------------------------------------------|:------:|:-------:|:--------:|:-------:|:------:|:-----------:|
|COCO 2014 Detection|2014|80|83,000|41,000|Box mAP|[Project](https://www.kaggle.com/datasets/jeffaudi/coco-2014-dataset-for-yolov3)|
|COCO 2017 Detection|2017|80|118,000|5,000|Box mAP|[Project](https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset)|
|LVIS|2019|1203|118,000|5,000|Box mAP|[Project](https://www.lvisdataset.org/)|
|ODinW|2022|314|132,413|20,070|Box mAP|[Project](https://eval.ai/web/challenges/challenge-page/1839/overview)|

#### Semantic Segmentation

| Dataset                                             |  Year  | Classes | Training | Testing |Evaluation Metric| Project|                                  
|-----------------------------------------------------|:------:|:-------:|:--------:|:-------:|:------:|:-----------:|
|PASCAL VOC 2012|2012|20|1,464|1,449|mIoU|[Project](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/)|
|PASCAL Content|2014|459|4,998|5,105|mIoU|[Project](https://www.cs.stanford.edu/~roozbeh/pascal-context/)|
|Cityscapes|2016|19|2,975|500|mIoU|[Project](https://www.cityscapes-dataset.com/)|
|ADE20k|2017|150|25,574|2,000|mIoU|[Project](https://groups.csail.mit.edu/vision/datasets/ADE20K/)|

### Benchmarks for MLLMs

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[TextVQA: Towards VQA Models That Can Read](https://arxiv.org/abs/1904.08920)|CVPR 2019|-|
|[DocVQA: A Dataset for VQA on Document Images](https://arxiv.org/abs/2007.00398)|WACV 2021|-|
|[ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning](https://arxiv.org/abs/2203.10244)|ACL Findings 2022|[Code](https://github.com/vis-nlp/chartqa)|
|[POPE: Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355)|EMNLP 2023|[Code](https://github.com/RUCAIBox/POPE)|
|[MMBench: Is Your Multi-modal Model an All-around Player?](https://arxiv.org/abs/2307.06281)|ECCV 2024|[Code](https://github.com/open-compass/MMBench)|
|[SEED-Bench: Benchmarking Multimodal LLMs with Generative Comprehension](https://arxiv.org/abs/2307.16125)|CVPR 2024|[Code](https://github.com/AILab-CVC/SEED-Bench)|
|[MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI](https://arxiv.org/abs/2311.16502)|CVPR 2024|[Project](https://mmmu-benchmark.github.io/)|
|[MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts](https://arxiv.org/abs/2310.02255)|ICLR 2024|[Project](https://mathvista.github.io/)|
|[MM-Vet: Evaluating Large Multimodal Models for Integrated Capabilities](https://arxiv.org/abs/2308.02490)|ICML 2024|[Code](https://github.com/yuweihao/mm-vet)|
|[HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models](https://arxiv.org/abs/2310.14566)|CVPR 2024|[Code](https://github.com/tianyi-lab/hallusionbench)|
|[MMStar: Are We on the Right Way for Evaluating Large Vision-Language Models?](https://arxiv.org/abs/2403.20330)|NeurIPS 2024|[Code](https://github.com/MMStar-Benchmark/MMStar)|
|[MathVerse: Does Your Multi-modal LLM Truly See the Diagrams in Visual Math Problems?](https://arxiv.org/abs/2403.14624)|ECCV 2024|-|
|[MMT-Bench: A Comprehensive Multimodal Benchmark for Evaluating Large Vision-Language Models Towards Multitask AGI](https://arxiv.org/abs/2404.16006)|ICML 2024|-|
|[BLINK: Multimodal Large Language Models Can See but Not Perceive](https://arxiv.org/abs/2404.12390)|ECCV 2024|-|
|[MVBench: A Comprehensive Multi-modal Video Understanding Benchmark](https://arxiv.org/abs/2311.17005)|CVPR 2024|-|
|[OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models](https://arxiv.org/abs/2305.07895)|SCIS 2024|-|
|[LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding](https://arxiv.org/abs/2407.15754)|NeurIPS 2024|[Code](https://github.com/longvideobench/longvideobench)|
|[MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models](https://arxiv.org/abs/2306.13394)|NeurIPS 2025|[Code](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation)|
|[Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis](https://arxiv.org/abs/2405.21075)|CVPR 2025|[Project](https://video-mme.github.io/)|
|[MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark](https://arxiv.org/abs/2409.02813)|ACL 2025|[Project](https://mmmu-benchmark.github.io/#leaderboard)|
|[MLVU: Benchmarking Multi-task Long Video Understanding](https://arxiv.org/abs/2406.04264)|CVPR 2025|-|
|[MME-RealWorld: Could Your Multimodal LLM Challenge High-Resolution Real-World Scenarios that are Difficult for Humans?](https://arxiv.org/abs/2408.13257)|ICLR 2025|-|
|[VSI-Bench: Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces](https://arxiv.org/abs/2412.14171)|CVPR 2025|[Code](https://github.com/vision-x-nyu/thinking-in-space)|

### Benchmarks for VLAs

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning](https://arxiv.org/abs/1910.10897)|CoRL 2019|-|
|[RLBench: The Robot Learning Benchmark & Learning Environment](https://arxiv.org/abs/1909.12271)|RA-L 2020|-|
|[ALFRED: A Benchmark for Interpreting Grounded Instructions for Everyday Tasks](https://arxiv.org/abs/1912.01734)|CVPR 2020|-|
|[CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks](https://arxiv.org/abs/2112.03227)|RA-L 2022|[Code](https://github.com/mees/calvin)|
|[VLMbench: A Compositional Benchmark for Vision-and-Language Manipulation](https://arxiv.org/abs/2206.08522)|NeurIPS 2022|-|
|[BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation](https://arxiv.org/abs/2403.09227)|CoRL 2022|-|
|[LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310)|NeurIPS 2023|[Project](https://libero-project.github.io/)|
|[ManiSkill2: A Unified Benchmark for Generalizable Manipulation Skills](https://arxiv.org/abs/2302.04659)|ICLR 2023|-|
|[SimplerEnv: Evaluating Real-World Robot Manipulation Policies in Simulation](https://arxiv.org/abs/2405.05941)|CoRL 2024|[Project](https://simpler-env.github.io/)|
|[RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots](https://arxiv.org/abs/2406.02523)|RSS 2024|[Code](https://github.com/robocasa/robocasa)|
|[THE COLOSSEUM: A Benchmark for Evaluating Generalization for Robotic Manipulation](https://arxiv.org/abs/2402.08191)|RSS 2024|[Code](https://github.com/robot-colosseum/robot-colosseum)|
|[ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI](https://arxiv.org/abs/2410.00425)|RSS 2025|-|
|[VLABench: A Large-Scale Benchmark for Language-Conditioned Robotics Manipulation with Long-Horizon Reasoning Tasks](https://arxiv.org/abs/2412.18194)|ICCV 2025|-|
|[EmbodiedBench: Comprehensive Benchmarking Multi-modal Large Language Models for Vision-Driven Embodied Agents](https://arxiv.org/abs/2502.09560)|ICML 2025|[Code](https://github.com/EmbodiedBench/EmbodiedBench)|
|[RoboTwin: Dual-Arm Robot Benchmark with Generative Digital Twins](https://arxiv.org/abs/2504.13059)|CVPR 2025|-|

## CLIP-style VLMs

Dual-encoder VLMs that learn aligned image-text embeddings and transfer to visual recognition in a zero-shot or few-shot manner. This part follows the taxonomy of our TPAMI survey.

### Pre-training

#### Pre-training with Contrastive Objective

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/pdf/2103.00020.pdf)|ICML 2021|[Code](https://github.com/openai/CLIP)|
|[ALIGN: Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision](https://arxiv.org/pdf/2102.05918.pdf)|ICML 2021|-|
|[Florence: A New Foundation Model for Computer Vision](https://arxiv.org/abs/2111.11432)|arXiv 2021|-|
|[OTTER: Data Efficient Language-Supervised Zero-Shot Recognition with Optimal Transport Distillation](https://github.com/facebookresearch/OTTER)|ICLR 2022|[Code](https://github.com/facebookresearch/OTTER)|
|[RegionClip: Region-based Language-Image Pretraining](https://arxiv.org/abs/2112.09106)|CVPR 2022|[Code](https://github.com/microsoft/RegionCLIP)|
|[DeCLIP: Supervision Exists Everywhere: A Data Efficient Contrastive Language-Image Pre-training Paradigm](https://arxiv.org/abs/2110.05208)|ICLR 2022|[Code](https://github.com/Sense-GVT/DeCLIP)|
|[FILIP: Fine-grained Interactive Language-Image Pre-Training](https://arxiv.org/abs/2111.07783)|ICLR 2022|-|
|[KELIP: Large-scale Bilingual Language-Image Contrastive Learning](https://arxiv.org/abs/2203.14463)|ICLRW 2022|[Code](https://github.com/navervision/KELIP)|
|[ZeroVL: Contrastive Vision-Language Pre-training with Limited Resources](https://arxiv.org/abs/2112.09331)|ECCV 2022|[Code](https://github.com/zerovl/ZeroVL)|
|[SLIP: Self-supervision meets Language-Image Pre-training](https://arxiv.org/abs/2112.12750)|ECCV 2022|[Code](https://github.com/facebookresearch/SLIP)|
|[UniCL: Unified Contrastive Learning in Image-Text-Label Space](https://arxiv.org/abs/2204.03610)|CVPR 2022|[Code](https://github.com/microsoft/UniCL)|
|[LiT: Zero-Shot Transfer with Locked-image text Tuning](https://arxiv.org/abs/2111.07991)|CVPR 2022|[Code](https://google-research.github.io/vision_transformer/lit/)|
|[GroupViT: Semantic Segmentation Emerges from Text Supervision](https://arxiv.org/abs/2202.11094)|CVPR 2022|[Code](https://github.com/NVlabs/GroupViT)|
|[PyramidCLIP: Hierarchical Feature Alignment for Vision-language Model Pretraining](https://arxiv.org/abs/2204.14095)|NeurIPS 2022|-|
|[UniCLIP: Unified Framework for Contrastive Language-Image Pre-training](https://arxiv.org/abs/2209.13430)|NeurIPS 2022|-|
|[K-LITE: Learning Transferable Visual Models with External Knowledge](https://arxiv.org/abs/2204.09222)|NeurIPS 2022|[Code](https://github.com/microsoft/klite)|
|[FIBER: Coarse-to-Fine Vision-Language Pre-training with Fusion in the Backbone](https://arxiv.org/abs/2206.07643)|NeurIPS 2022|[Code](https://github.com/microsoft/FIBER)|
|[Chinese CLIP: Contrastive Vision-Language Pretraining in Chinese](https://arxiv.org/abs/2211.01335)|arXiv 2022|[Code](https://github.com/OFA-Sys/Chinese-CLIP)|
|[AltCLIP: Altering the Language Encoder in CLIP for Extended Language Capabilities](https://arxiv.org/abs/2211.06679)|ACL Findings 2023|[Code](https://github.com/FlagAI-Open/FlagAI/tree/master/examples/AltCLIP)|
|[SegCLIP: Patch Aggregation with Learnable Centers for Open-Vocabulary Semantic Segmentation](https://arxiv.org/abs/2211.14813)|ICML 2023|[Code](https://github.com/ArrowLuo/SegCLIP)|
|[NLIP: Noise-robust Language-Image Pre-training](https://arxiv.org/abs/2212.07086)|AAAI 2023|-|
|[PaLI: A Jointly-Scaled Multilingual Language-Image Model](https://arxiv.org/abs/2209.06794)|ICLR 2023|[Project](https://ai.googleblog.com/2022/09/pali-scaling-language-image-learning-in.html)|
|[HiCLIP: Contrastive Language-Image Pretraining with Hierarchy-aware Attention](https://arxiv.org/abs/2303.02995)|ICLR 2023|[Code](https://github.com/jeykigung/hiclip)|
|[CLIPPO: Image-and-Language Understanding from Pixels Only](https://arxiv.org/abs/2212.08045)|CVPR 2023|[Code](https://github.com/google-research/big_vision)|
|[RA-CLIP: Retrieval Augmented Contrastive Language-Image Pre-training](https://openaccess.thecvf.com/content/CVPR2023/papers/Xie_RA-CLIP_Retrieval_Augmented_Contrastive_Language-Image_Pre-Training_CVPR_2023_paper.pdf)|CVPR 2023|-|
|[DeAR: Debiasing Vision-Language Models with Additive Residuals](https://arxiv.org/abs/2303.10431)|CVPR 2023|-|
|[Filtering, Distillation, and Hard Negatives for Vision-Language Pre-Training](https://arxiv.org/abs/2301.02280)|CVPR 2023|[Code](https://github.com/facebookresearch/diht)|
|[LaCLIP: Improving CLIP Training with Language Rewrites](https://arxiv.org/abs/2305.20088)|NeurIPS 2023|[Code](https://github.com/LijieFan/LaCLIP)|
|[ALIP: Adaptive Language-Image Pre-training with Synthetic Caption](https://arxiv.org/pdf/2308.08428.pdf)|ICCV 2023|[Code](https://github.com/deepglint/ALIP)|
|[GrowCLIP: Data-aware Automatic Model Growing for Large-scale Contrastive Language-Image Pre-training](https://arxiv.org/pdf/2308.11331v1.pdf)|ICCV 2023|-|
|[CLIPpy: Perceptual Grouping in Contrastive Vision-Language Models](https://arxiv.org/abs/2210.09996)|ICCV 2023|-|
|[Sigmoid Loss for Language Image Pre-Training](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.pdf)|CVPR 2023|[Code](https://github.com/google-research/big_vision)|
|[CLIPS: An Enhanced CLIP Framework for Learning with Synthetic Captions](https://arxiv.org/abs/2411.16828)|arXiv 2024|[Code](https://github.com/UCSC-VLAA/CLIPS)|
|[LoTLIP: Improving Language-Image Pre-training for Long Text Understanding](https://papers.nips.cc/paper_files/paper/2024/file/77828623211df05497ce3658300dafd9-Paper-Conference.pdf)|NeurIPS 2024|[Project](https://wuw2019.github.io/lot-lip)|
|[PLIP: Language-Image Pre-training for Person Representation Learning](https://papers.nips.cc/paper_files/paper/2024/file/510ad3018bbdc5b6e3b10646e2e35771-Paper-Conference.pdf)|NeurIPS 2024|[Code](https://github.com/Zplusdragon/PLIP)|
|[ViTamin: Designing Scalable Vision Models in the Vision-Language Era](https://arxiv.org/abs/2404.02132v1)|CVPR 2024|[Code](https://github.com/Beckschen/ViTamin)|
|[Iterated Learning Improves Compositionality in Large Vision-Language Models](https://arxiv.org/abs/2404.02145v1)|CVPR 2024|-|
|[FairCLIP: Harnessing Fairness in Vision-Language Learning](https://arxiv.org/abs/2403.19949v1)|CVPR 2024|[Code](https://ophai.hms.harvard.edu/datasets/fairvlmed10k)|
|[Retrieval-Enhanced Contrastive Vision-Text Models](https://arxiv.org/abs/2306.07196)|ICLR 2024|-|

#### Pre-training with Generative Objective

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[FLAVA: A Foundational Language And Vision Alignment Model](https://arxiv.org/abs/2112.04482)|CVPR 2022|[Code](https://github.com/facebookresearch/multimodal/tree/main/examples/flava)|
|[CoCa: Contrastive Captioners are Image-Text Foundation Models](https://arxiv.org/abs/2205.01917)|TMLR 2022|[Code](https://github.com/lucidrains/CoCa-pytorch)|
|[Too Large; Data Reduction for Vision-Language Pre-Training](https://arxiv.org/abs/2305.20087)|ICCV 2023|[Code](https://github.com/showlab/data-centric.vlp)|
|[SAM: Segment Anything](https://arxiv.org/abs/2304.02643)|ICCV 2023|[Code](https://github.com/facebookresearch/segment-anything)|
|[SEEM: Segment Everything Everywhere All at Once](https://arxiv.org/pdf/2304.06718.pdf)|NeurIPS 2023|[Code](https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once)|
|[Semantic-SAM: Segment and Recognize Anything at Any Granularity](https://arxiv.org/pdf/2307.04767.pdf)|ECCV 2024|[Code](https://github.com/UX-Decoder/Semantic-SAM)|
|[Generative Region-Language Pretraining for Open-Ended Object Detection](https://arxiv.org/pdf/2403.10191v1.pdf)|CVPR 2024|[Code](https://github.com/FoundationVision/GenerateU)|
|[Enhancing Vision-Language Pre-training with Rich Supervisions](https://arxiv.org/pdf/2403.03346v1.pdf)|CVPR 2024|-|
|[Efficient Vision-Language Pre-training by Cluster Masking](https://arxiv.org/pdf/2405.08815)|CVPR 2024|[Code](https://github.com/Zi-hao-Wei/Efficient-Vision-Language-Pre-training-by-Cluster-Masking)|

#### Pre-training with Alignment Objective

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[GLIP: Grounded Language-Image Pre-training](https://arxiv.org/abs/2112.03857)|CVPR 2022|[Code](https://github.com/microsoft/GLIP)|
|[DetCLIP: Dictionary-Enriched Visual-Concept Paralleled Pre-training for Open-world Detection](https://arxiv.org/abs/2209.09407)|NeurIPS 2022|-|
|[nCLIP: Non-Contrastive Learning Meets Language-Image Pre-Training](https://arxiv.org/abs/2210.09304)|CVPR 2023|[Code](https://github.com/shallowtoil/xclip)|
|[Do Vision and Language Encoders Represent the World Similarly?](https://openaccess.thecvf.com/content/CVPR2024/papers/Maniparambil_Do_Vision_and_Language_Encoders_Represent_the_World_Similarly_CVPR_2024_paper.pdf)|CVPR 2024|[Code](https://github.com/mayug/0-shot-llm-vision)|
|[Non-autoregressive Sequence-to-Sequence Vision-Language Models](https://arxiv.org/abs/2403.02249v1)|CVPR 2024|-|
|[MMRL: Multi-Modal Representation Learning for Vision-Language Models](https://arxiv.org/abs/2503.08497)|CVPR 2025|[Code](https://github.com/yunncheng/MMRL)|
|[HIVE: Hierarchical Pre-Training of Vision Encoders with Large Language Models](https://arxiv.org/abs/2604.00086)|CVPR 2026 Workshop|[Code](https://github.com/eugenelet/HIVE)|

### Transfer Learning

#### Transfer with Prompt Tuning

##### Transfer with Text Prompt Tuning

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[CoOp: Learning to Prompt for Vision-Language Models](https://arxiv.org/abs/2109.01134)|IJCV 2022|[Code](https://github.com/KaiyangZhou/CoOp)|
|[CoCoOp: Conditional Prompt Learning for Vision-Language Models](https://arxiv.org/abs/2203.05557)|CVPR 2022|[Code](https://github.com/KaiyangZhou/CoOp)|
|[ProDA: Prompt Distribution Learning](https://arxiv.org/abs/2205.03340)|CVPR 2022|-|
|[DenseClip: Language-Guided Dense Prediction with Context-Aware Prompting](https://arxiv.org/abs/2112.01518)|CVPR 2022|[Code](https://github.com/raoyongming/DenseCLIP)|
|[TPT: Test-time prompt tuning for zero-shot generalization in vision-language models](https://arxiv.org/abs/2209.07511)|NeurIPS 2022|[Code](https://github.com/azshue/TPT)|
|[DualCoOp: Fast Adaptation to Multi-Label Recognition with Limited Annotations](https://arxiv.org/abs/2206.09541)|NeurIPS 2022|[Code](https://github.com/sunxm2357/DualCoOp)|
|[CPL: Counterfactual Prompt Learning for Vision and Language Models](https://arxiv.org/abs/2210.10362)|EMNLP 2022|[Code](https://github.com/eric-ai-lab/CPL)|
|[UPL: Unsupervised Prompt Learning for Vision-Language Models](https://arxiv.org/abs/2204.03649)|arXiv 2022|[Code](https://github.com/tonyhuang2022/UPL)|
|[Bayesian Prompt Learning for Image-Language Model Generalization](https://arxiv.org/abs/2210.02390v2)|ICCV 2023|-|
|[ProGrad: Prompt-aligned Gradient for Prompt Tuning](https://arxiv.org/abs/2205.14865)|ICCV 2023|[Code](https://github.com/BeierZhu/Prompt-align)|
|[LoCoOp: Few-Shot Out-of-Distribution Detection via Prompt Learning](https://papers.nips.cc/paper_files/paper/2023/file/f0606b882692637835e8ac981089eccd-Paper-Conference.pdf)|NeurIPS 2023|[Code](https://github.com/AtsuMiyai/LoCoOp)|
|[SubPT: Understanding and Mitigating Overfitting in Prompt Tuning for Vision-Language Models](https://arxiv.org/abs/2211.02219)|TCSVT 2023|[Code](https://github.com/machengcheng2016/Subspace-Prompt-Learning)|
|[LASP: Text-to-Text Optimization for Language-Aware Soft Prompting of Vision & Language Models](https://arxiv.org/abs/2210.01115)|CVPR 2023|[Code](https://www.adrianbulat.com/lasp)|
|[Texts as Images in Prompt Tuning for Multi-Label Image Recognition](https://arxiv.org/abs/2211.12739)|CVPR 2023|[code](https://github.com/guozix/TaI-DPT)
|[Visual-Language Prompt Tuning with Knowledge-guided Context Optimization](https://arxiv.org/abs/2303.13283)|CVPR 2023|[Code](https://github.com/htyao89/KgCoOp)|
|[Learning to Name Classes for Vision and Language Models](https://arxiv.org/abs/2304.01830v1)|CVPR 2023|-|
|[PLOT: Prompt Learning with Optimal Transport for Vision-Language Models](https://arxiv.org/abs/2210.01253)|ICLR 2023|[Code](https://github.com/CHENGY12/PLOT)|
|[CuPL: What does a platypus look like? Generating customized prompts for zero-shot image classification](https://arxiv.org/abs/2209.03320)|ICCV 2023|[Code](https://github.com/sarahpratt/CuPL)|
|[Enhancing CLIP with CLIP: Exploring Pseudolabeling for Limited-Label Prompt Tuning](https://arxiv.org/abs/2306.01669)|NeurIPS 2023|[Code](http://github.com/BatsResearch/menghini-enhanceCLIPwithCLIP-code)|
|[Why Is Prompt Tuning for Vision-Language Models Robust to Noisy Labels?](https://arxiv.org/pdf/2307.11978v1.pdf)|ICCV 2023|[Code](https://github.com/CEWu/PTNL)|
|[Gradient-Regulated Meta-Prompt Learning for Generalizable Vision-Language Models](https://arxiv.org/pdf/2303.06571.pdf)|ICCV 2023|-|
|[Knowledge-Aware Prompt Tuning for Generalizable Vision-Language Models](https://arxiv.org/pdf/2308.11186v1.pdf)|ICCV 2023|-|
|[Read-only Prompt Optimization for Vision-Language Few-shot Learning](https://arxiv.org/pdf/2308.14960.pdf)|ICCV 2023|[Code](https://github.com/mlvlab/RPO)|
|[Bayesian Prompt Learning for Image-Language Model Generalization](https://arxiv.org/pdf/2210.02390.pdf)|ICCV 2023|[Code](https://github.com/saic-fi/Bayesian-Prompt-Learning)|
|[Distribution-Aware Prompt Tuning for Vision-Language Models](https://arxiv.org/pdf/2309.03406.pdf)|ICCV 2023|[Code](https://github.com/mlvlab/DAPT)|
|[LPT: Long-Tailed Prompt Tuning For Image Classification](https://arxiv.org/pdf/2210.01033.pdf)|ICCV 2023|[Code](https://github.com/DongSky/LPT)|
|[Diverse Data Augmentation with Diffusions for Effective Test-time Prompt Tuning](https://openaccess.thecvf.com/content/ICCV2023/papers/Feng_Diverse_Data_Augmentation_with_Diffusions_for_Effective_Test-time_Prompt_Tuning_ICCV_2023_paper.pdf)|ICCV 2023|[Code](https://github.com/chunmeifeng/DiffTPT)|
|[SoftCPT: Prompt Tuning with Soft Context Sharing for Vision-Language Models](https://arxiv.org/abs/2208.13474)|Neurocomputing 2024|[Code](https://github.com/kding1225/softcpt)|
|[ProTeCt: Prompt Tuning for Hierarchical Consistency](https://arxiv.org/abs/2306.02240)|CVPR 2024|-|
|[IPO: Interpretable Prompt Optimization for Vision-Language Models](https://papers.nips.cc/paper_files/paper/2024/file/e52e4de8689a9955b6d3ff421d019387-Paper-Conference.pdf)|NeurIPS 2024|-|
|[Few-Shot Adversarial Prompt Learning on Vision-Language Models](https://papers.nips.cc/paper_files/paper/2024/file/05aedcaf4bc6e78a5e22b4cf9114c5e8-Paper-Conference.pdf)|NeurIPS 2024|[Code](https://github.com/lionel-w2/FAP)|
|[LMPT: Prompt Tuning with Class-Specific Embedding Loss for Long-tailed Multi-Label Visual Recognition](https://arxiv.org/abs/2305.04536)|ACLW 2024|[Code](https://github.com/richard-peng-xia/LMPT)|
|[Text-driven Prompt Generation for Vision-Language Models in Federated Learning](https://arxiv.org/abs/2310.06123)|ICLR 2024|-|
|[C-TPT: Calibrated Test-Time Prompt Tuning for Vision-Language Models via Text Feature Dispersion](https://openreview.net/pdf?id=jzzEHTBFOT)|ICLR 2024|-|
|[Prompt Gradient Projection for Continual Learning](https://openreview.net/pdf?id=EH2O3h7sBI)|ICLR 2024|-|
|[Nemesis: Normalizing the soft-prompt vectors of vision-language models](https://openreview.net/pdf?id=zmJDzPh1Dm)|ICLR 2024|[Code](https://github.com/ShyFoo/Nemesis)|
|[DePT: Decomposed Prompt Tuning for Parameter-Efficient Fine-tuning](https://arxiv.org/abs/2309.05173)|ICLR 2024|[Code](https://github.com/ZhengxiangShi/DePT)|
|[TCP:Textual-based Class-aware Prompt tuning for Visual-Language Model](https://arxiv.org/abs/2311.18231)|CVPR 2024|[Code](https://github.com/htyao89/Textual-based_Class-aware_prompt_tuning/)|
|[One Prompt Word is Enough to Boost Adversarial Robustness for Pre-trained Vision-Language Models](https://arxiv.org/abs/2403.01849v1)|CVPR 2024|[Code](https://github.com/TreeLLi/APT)|
|[Any-Shift Prompting for Generalization over Distributions](https://arxiv.org/abs/2402.10099)|CVPR 2024|-|
|[Towards Better Vision-Inspired Vision-Language Models](https://www.lamda.nju.edu.cn/caoyh/files/VIVL.pdf)|CVPR 2024|-|
|[Mind the Interference: Retaining Pre-trained Knowledge in Parameter Efficient Continual Learning of Vision-Language Models](https://arxiv.org/pdf/2407.05342v1)|ECCV 2024|[Code](https://github.com/lloongx/DIKI)|
|[Historical Test-time Prompt Tuning for Vision Foundation Models](https://arxiv.org/pdf/2410.20346)|NeurIPS 2024|–|
|[NLPrompt: Noise-Label Prompt Learning for Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Pan_NLPrompt_Noise-Label_Prompt_Learning_for_Vision-Language_Models_CVPR_2025_paper.pdf)|CVPR 2025|[Code](https://github.com/qunovo/NLPrompt)|
|[Task-Aware Clustering for Prompting Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Hao_Task-Aware_Clustering_for_Prompting_Vision-Language_Models_CVPR_2025_paper.pdf)|CVPR 2025|[Code](https://github.com/FushengHao/TAC)|
|[TAPT: Test-Time Adversarial Prompt Tuning for Robust Inference in Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_TAPT_Test-Time_Adversarial_Prompt_Tuning_for_Robust_Inference_in_Vision-Language_CVPR_2025_paper.pdf)|CVPR 2025|[Code](https://github.com/xinwong/TAPT)|
|[R-TPT: Improving Adversarial Robustness of Vision-Language Models through Test-Time Prompt Tuning](https://openaccess.thecvf.com/content/CVPR2025/papers/Sheng_R-TPT_Improving_Adversarial_Robustness_of_Vision-Language_Models_through_Test-Time_Prompt_CVPR_2025_paper.pdf)|CVPR 2025|[Code](https://github.com/TomSheng21/R-TPT)|
|[O-TPT: Orthogonality Constraints for Calibrating Test-time Prompt Tuning in Vision-Language Models](https://arxiv.org/pdf/2503.12096v1)|CVPR 2025|[Code](https://github.com/ashshaksharifdeen/O-TPT)|
|[DPC: Dual-Prompt Collaboration for Tuning Vision-Language Models](https://arxiv.org/pdf/2503.13443v1)|CVPR 2025|[Code](https://github.com/JREion/DPC)|
|[Efficient Test-Time Prompt Tuning for Vision-Language Models](https://link.springer.com/article/10.1007/s11263-026-03019-3) [arXiv](https://arxiv.org/abs/2408.05775)|IJCV 2026|-|

##### Transfer with Visual Prompt Tuning

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Exploring Visual Prompts for Adapting Large-Scale Models](https://arxiv.org/abs/2203.17274)|arXiv 2022|[Code](https://github.com/hjbahng/visual_prompting)|
|[Fine-Grained Visual Prompting](https://arxiv.org/abs/2306.04356)|NeurIPS 2023|-|
|[LoGoPrompt: Synthetic Text Images Can Be Good Visual Prompts for Vision-Language Models](https://arxiv.org/pdf/2309.01155v1.pdf)|ICCV 2023|[Code](https://chengshiest.github.io/logo/)|
|[Visual Prompt Tuning in Null Space for Continual Learning](https://papers.nips.cc/paper_files/paper/2024/file/0f06be0008bc568c88d76206aa17954f-Paper-Conference.pdf)|NeurIPS 2024|[Code](https://github.com/zugexiaodui/VPTinNSforCL)|
|[Improving Visual Prompt Tuning by Gaussian Neighborhood Minimization for Long-Tailed Visual Recognition](https://papers.nips.cc/paper_files/paper/2024/file/bc667ac84ef58f2b5022da97a465cbab-Paper-Conference.pdf)|NeurIPS 2024|[Code](https://github.com/Keke921/GNM-PT)|
|[Visual Fourier Prompt Tuning](https://papers.nips.cc/paper_files/paper/2024/file/0a0eba34ab2ff40ca2d2843324dcc4ab-Paper-Conference.pdf)|NeurIPS 2024|[Code](https://github.com/runtsang/VFPT)|
|[Progressive Visual Prompt Learning with Contrastive Feature Re-formation](https://arxiv.org/abs/2304.08386)|IJCV 2024|[Code](https://github.com/MCG-NJU/ProVP)|
|[Visual In-Context Prompting](https://arxiv.org/abs/2311.13601)|CVPR 2024|[Code](https://github.com/UX-Decoder/DINOv)|
|[FALIP: Visual Prompt as Foveal Attention Boosts CLIP Zero-Shot Performance](https://arxiv.org/abs/2407.05578v1)|ECCV 2024|[Code](https://pumpkin805.github.io/FALIP/)|
|[Retrieval-Enhanced Visual Prompt Learning for Few-shot Classification](https://arxiv.org/abs/2306.02243)|TCSVT 2026|-|
|[Learning to Select Visual In-Context Demonstrations](https://arxiv.org/abs/2603.26775)|CVPR 2026 Findings|[Code](https://github.com/eugenelet/Learning-to-Select-Visual-In-Context-Demonstrations)|

##### Transfer with Text and Visual Prompt Tuning

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[UPT: Unified Vision and Language Prompt Learning](https://arxiv.org/abs/2210.07225)|arXiv 2022|[Code](https://github.com/yuhangzang/upt)|
|[MaPLe: Multi-modal Prompt Learning](https://arxiv.org/abs/2210.03117)|CVPR 2023|[Code](https://github.com/muzairkhattak/multimodal-prompt-learning)|
|[MVLPT: Multitask Vision-Language Prompt Tuning](https://arxiv.org/abs/2211.11720)|WACV 2024|[Code](https://github.com/facebookresearch/vilbert-multi-task)|
|[CAVPT: Dual Modality Prompt Tuning for Vision-Language Pre-Trained Model](https://arxiv.org/abs/2208.08340)|TMM 2024|[Code](https://github.com/fanrena/DPT)|
|[Learning to Prompt Segment Anything Models](https://arxiv.org/pdf/2401.04651.pdf)|arXiv 2024|-|
|[An Image Is Worth 1000 Lies: Transferability of Adversarial Images across Prompts on Vision-Language Models](https://openreview.net/pdf?id=nc5GgFAvtk)|ICLR 2024|-|
|[GalLoP: Learning Global and Local Prompts for Vision-Language Models](https://arxiv.org/pdf/2407.01400)|ECCV 2024|-|
|[CLAP: Isolating Content from Style through Contrastive Learning with Augmented Prompts](https://arxiv.org/abs/2311.16445)|ECCV 2024|[Code](https://github.com/YichaoCai1/CLAP)|
|[Hierarchical Cross-modal Prompt Learning for Vision-Language Models](https://arxiv.org/pdf/2507.14976v1)|ICCV 2025|[Code](https://github.com/zzeoZheng/HiCroPL)|

#### Transfer with Feature Adapter

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Tip-Adapte: Training-free Adaption of CLIP for Few-shot Classification](https://arxiv.org/abs/2207.09519)|ECCV 2022|[Code](https://github.com/gaopengcuhk/Tip-Adapter)|
|[SVL-Adapter: Self-Supervised Adapter for Vision-Language Pretrained Models](https://arxiv.org/abs/2210.03794)|BMVC 2022|[Code](https://github.com/omipan/svl_adapter)|
|[CLIPPR: Improving Zero-Shot Models with Label Distribution Priors](https://arxiv.org/abs/2212.00784)|arXiv 2022|[Code](https://github.com/jonkahana/CLIPPR)|
|[SuS-X: Training-Free Name-Only Transfer of Vision-Language Models](https://arxiv.org/abs/2211.16198)|ICCV 2023|[Code](https://github.com/vishaal27/SuS-X)|
|[VL-PET: Vision-and-Language Parameter-Efficient Tuning via Granularity Control](https://arxiv.org/abs/2308.09804)|ICCV 2023|[Code](https://github.com/HenryHZY/VL-PET)|
|[SAM-Adapter: Adapting SAM in Underperformed Scenes: Camouflage, Shadow, Medical Image Segmentation, and More](https://arxiv.org/abs/2304.09148)|arXiv 2023|[Code](http://tianrun-chen.github.io/SAM-Adaptor/)|
|[Segment Anything in High Quality](https://arxiv.org/abs/2306.01567)|NeurIPS 2023|[Code](https://github.com/SysCV/SAM-HQ)|
|[Clip-Adapter: Better Vision-Language Models with Feature Adapters](https://arxiv.org/abs/2110.04544)|IJCV 2024|[Code](https://github.com/gaopengcuhk/CLIP-Adapter)|
|[SgVA-CLIP: Semantic-guided Visual Adapting of Vision-Language Models for Few-shot Image Classification](https://arxiv.org/abs/2211.16191)|TMM 2024|-|
|[CLAP: Contrastive Learning with Augmented Prompts for Robustness on Pretrained Vision-Language Models](https://arxiv.org/abs/2311.16445)|ECCV 2024|-|
|[AWT: Transferring Vision-Language Models via Augmentation, Weighting, and Transportation](https://arxiv.org/abs/2407.04603)|NeurIPS 2024|[Code](https://github.com/MCG-NJU/AWT)|
|[A Closer Look at the Few-Shot Adaptation of Large Vision-Language Models](https://arxiv.org/abs/2312.12730)|CVPR 2024|[Code](https://github.com/jusiro/CLAP)|
|[Efficient Test-Time Adaptation of Vision-Language Models](https://arxiv.org/abs/2403.18293v1)|CVPR 2024|[Code](https://kdiaaa.github.io/tda/)|
|[Dual Memory Networks: A Versatile Adaptation Approach for Vision-Language Models](https://arxiv.org/abs/2403.17589v1)|CVPR 2024|[Code](https://github.com/YBZh/DMN)|
|[One Last Attention for Your Vision-Language Model](https://arxiv.org/pdf/2507.15480v1)|ICCV 2025|[Code](https://github.com/khufia/RAda/tree/main)|
|[HGCLIP: Exploring Vision-Language Models with Graph Representations for Hierarchical Understanding](https://arxiv.org/abs/2311.14064)|COLING 2025|[Code](https://github.com/richard-peng-xia/HGCLIP)|

#### Transfer with Other Methods

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[VT-Clip: Enhancing Vision-Language Models with Visual-guided Texts](https://arxiv.org/abs/2112.02399)|arXiv 2021|-|
|[Wise-FT: Robust fine-tuning of zero-shot models](https://arxiv.org/abs/2109.01903)|CVPR 2022|[Code](https://github.com/mlfoundations/wise-ft)|
|[MaskCLIP: Extract Free Dense Labels from CLIP](https://arxiv.org/abs/2112.01071)|ECCV 2022|[Code](https://github.com/chongzhou96/MaskCLIP)|
|[MUST: Masked Unsupervised Self-training for Label-free Image Classification](https://arxiv.org/abs/2206.02967)|ICLR 2023| [Code](https://github.com/salesforce/MUST)|
|[CALIP: Zero-Shot Enhancement of CLIP with Parameter-free Attention](https://arxiv.org/abs/2209.14169)|AAAI 2023|[Code](https://github.com/ziyuguo99/calip)|
|[Semantic Prompt for Few-Shot Image Recognition](https://arxiv.org/abs/2303.14123v1)|CVPR 2023|-|
|[Prompt, Generate, then Cache: Cascade of Foundation Models makes Strong Few-shot Learners](https://arxiv.org/abs/2303.02151)|CVPR 2023|[Code](https://github.com/ZrrSkywalker/CaFo)|
|[Task Residual for Tuning Vision-Language Models](https://arxiv.org/abs/2211.10277)|CVPR 2023|[Code](https://github.com/geekyutao/TaskRes)|
|[Deeply Coupled Cross-Modal Prompt Learning](https://arxiv.org/abs/2305.17903)|ACL 2023|[Code](https://github.com/GingL/CMPA)|
|[Prompt Ensemble Self-training for Open-Vocabulary Domain Adaptation](https://arxiv.org/abs/2306.16658)|arXiv 2023|-|
|[Chils: Zero-shot image classification with hierarchical label sets](https://proceedings.mlr.press/v202/novack23a/novack23a.pdf)|ICML 2023|[Code](https://github.com/acmi-lab/CHILS)|
|[Improving Zero-shot Generalization and Robustness of Multi-modal Models](https://openaccess.thecvf.com/content/CVPR2023/papers/Ge_Improving_Zero-Shot_Generalization_and_Robustness_of_Multi-Modal_Models_CVPR_2023_paper.pdf)|CVPR 2023|[Code](https://github.com/gyhandy/Hierarchy-CLIP)|
|[Exploiting Category Names for Few-Shot Classification with Vision-Language Models](https://openreview.net/pdf?id=w25Q9Ttjrs)|ICLR W 2023|-|
|[Regularized Mask Tuning: Uncovering Hidden Knowledge in Pre-trained Vision-Language Models](https://arxiv.org/pdf/2307.15049v1.pdf)|ICCV 2023|[Code](https://wuw2019.github.io/RMT/)|
|[PromptStyler: Prompt-driven Style Generation for Source-free Domain Generalization](https://arxiv.org/pdf/2307.15199v1.pdf)|ICCV 2023|[Code](https://promptstyler.github.io/)|
|[PADCLIP: Pseudo-labeling with Adaptive Debiasing in CLIP for Unsupervised Domain Adaptation](https://assets.amazon.science/ff/08/64f27eb54b82a0c59c95dc138af4/padclip-pseudo-labeling-with-adaptive-debiasing-in-clip.pdf)|ICCV 2023|-|
|[Black Box Few-Shot Adaptation for Vision-Language models](https://arxiv.org/pdf/2304.01752.pdf)|ICCV 2023|[Code](https://github.com/saic-fi/LFA)|
|[AD-CLIP: Adapting Domains in Prompt Space Using CLIP](https://arxiv.org/pdf/2308.05659.pdf)|ICCVW 2023|-|
|[Personalize Segment Anything Model with One Shot](https://arxiv.org/abs/2305.03048)|ICLR 2024|[Code](https://github.com/ZrrSkywalker/Personalize-SAM)|
|[Beyond Sole Strength: Customized Ensembles for Generalized Vision-Language Models](https://arxiv.org/abs/2311.17091)|ICML 2024|[Code](https://github.com/zhiheLu/Ensemble_VLM)|
|[Language Models as Black-Box Optimizers for Vision-Language Models](https://arxiv.org/abs/2309.05950)|CVPR 2024|-|
|[Matcher: Segment Anything with One Shot Using All-Purpose Feature Matching](https://arxiv.org/abs/2305.13310)|ICLR 2024|[Code](https://github.com/aim-uofa/Matcher)|
|[Consistency-guided Prompt Learning for Vision-Language Models](https://arxiv.org/abs/2306.01195)|ICLR 2024|-|
|[Efficient Test-Time Adaptation of Vision-Language Models](https://arxiv.org/abs/2403.18293v1)|CVPR 2024|[Code](https://kdiaaa.github.io/tda/)|
|[Dual Memory Networks: A Versatile Adaptation Approach for Vision-Language Models](https://arxiv.org/abs/2403.17589v1)|CVPR 2024|[Code](https://github.com/YBZh/DMN)|
|[A Closer Look at the Few-Shot Adaptation of Large Vision-Language Models](https://arxiv.org/abs/2312.12730)|CVPR 2024|[Code](https://github.com/jusiro/CLAP)|
|[Anchor-based Robust Finetuning of Vision-Language Models](https://arxiv.org/abs/2404.06244)|CVPR 2024||
|[Pre-trained Vision and Language Transformers Are Few-Shot Incremental Learners](https://arxiv.org/abs/2404.02117v1)|CVPR 2024|[Code](https://github.com/KHU-AGI/PriViLege)|
|[Realistic Test-Time Adaptation of Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Zanella_Realistic_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2025_paper.pdf)|CVPR 2025|[Code](https://github.com/MaxZanella/StatA)|
|[Bayesian Test-Time Adaptation for Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_Bayesian_Test-Time_Adaptation_for_Vision-Language_Models_CVPR_2025_paper.pdf)|CVPR 2025|-|
|[Adaptive Parameter Selection for Tuning Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Adaptive_Parameter_Selection_for_Tuning_Vision-Language_Models_CVPR_2025_paper.pdf)|CVPR 2025|-|
|[Skip Tuning: Pre-trained Vision-Language Models are Effective and Efficient Adapters Themselves](https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_Skip_Tuning_Pre-trained_Vision-Language_Models_are_Effective_and_Efficient_Adapters_CVPR_2025_paper.pdf)|CVPR 2025|[Code](https://github.com/Koorye/SkipTuning)|
|[MJev-Spatial: System One Spatial Intelligence via Native Attention Matching](https://arxiv.org/abs/2610.22276)|arXiv 2026|[Code](https://github.com/Fr0zenCrane/MJev-Spatial)|
|[DECENT: Distribution-aware Prototypical Calibration with Fine-grained Voting for VLM Misclassification Detection](https://aclanthology.org/2026.emnlp-main.1665/)|EMNLP 2026|-|

### Knowledge Distillation

#### Knowledge Distillation for Object Detection

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Bridging the Gap between Object and Image-level Representations for Open-Vocabulary Detection](https://papers.nips.cc/paper_files/paper/2022/file/dabf612543b97ea9c8f46d058d33cf74-Paper-Conference.pdf)|NeurIPS 2022|[Code](https://github.com/hanoonaR/object-centric-ovd)|
|[ViLD: Open-vocabulary Object Detection via Vision and Language Knowledge Distillation](https://arxiv.org/abs/2104.13921)|ICLR 2022|[Code](https://github.com/tensorflow/tpu/tree/master/models/official/detection/projects/vild)|
|[DetPro: Learning to Prompt for Open-Vocabulary Object Detection with Vision-Language Model](https://arxiv.org/abs/2203.14940)|CVPR 2022|[Code](https://github.com/dyabel/detpro)|
|[XPM: Open-Vocabulary Instance Segmentation via Robust Cross-Modal Pseudo-Labeling](https://arxiv.org/abs/2111.12698)|CVPR 2022|[Code](https://github.com/hbdat/cvpr22_cross_modal_pseudo_labeling)|
|[Bridging the Gap between Object and Image-level Representations for Open-Vocabulary Detection](https://arxiv.org/abs/2207.03482)|NeurIPS 2022|[Code](https://github.com/hanoonaR/object-centric-ovd)|
|[PromptDet: Towards Open-vocabulary Detection using Uncurated Images](https://arxiv.org/abs/2203.16513)|ECCV 2022|[Code](https://github.com/fcjian/PromptDet)|
|[PB-OVD: Open Vocabulary Object Detection with Pseudo Bounding-Box Labels](https://arxiv.org/abs/2111.09452)|ECCV 2022|[Code](https://github.com/salesforce/PB-OVD)|
|[OV-DETR: Open-Vocabulary DETR with Conditional Matching](https://arxiv.org/abs/2203.11876)|ECCV 2022|[Code](https://github.com/yuhangzang/OV-DETR)|
|[Detic: Detecting Twenty-thousand Classes using Image-level Supervision](https://arxiv.org/abs/2201.02605)|ECCV 2022|[Code](https://github.com/facebookresearch/Detic)|
|[OWL-ViT: Simple Open-Vocabulary Object Detection with Vision Transformers](https://arxiv.org/abs/2205.06230)|ECCV 2022|[Code](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)|
|[VL-PLM: Exploiting Unlabeled Data with Vision and Language Models for Object Detection](https://arxiv.org/abs/2207.08954)|ECCV 2022|[Code](https://github.com/xiaofeng94/VL-PLM)|
|[ZSD-YOLO: Zero-shot Object Detection Through Vision-Language Embedding Alignment](https://arxiv.org/abs/2109.12066)|ICDM Workshop 2022|[Code](https://github.com/Johnathan-Xie/ZSD-YOLO)|
|[HierKD: Open-Vocabulary One-Stage Detection with Hierarchical Visual-Language Knowledge Distillation](https://arxiv.org/abs/2203.10593)|CVPR 2022|[Code](https://github.com/mengqiDyangge/HierKD)|
|[CoDet: Co-Occurrence Guided Region-Word Alignment for Open-Vocabulary Object Detection](https://papers.nips.cc/paper_files/paper/2023/file/e10a6a906ef323efaf708f76cf3c1d1e-Paper-Conference.pdf)|NeurIPS 2023|[Code](https://github.com/CVMI-Lab/CoDet)|
|[Scaling Open-Vocabulary Object Detection](https://papers.nips.cc/paper_files/paper/2023/file/e6d58fc68c0f3c36ae6e0e64478a69c0-Paper-Conference.pdf)|NeurIPS 2023|[Code](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)|
|[VLDet: Learning Object-Language Alignments for Open-Vocabulary Object Detection](https://arxiv.org/abs/2211.14843)|ICLR 2023|[Code](https://github.com/clin1223/VLDet)|
|[F-VLM: Open-Vocabulary Object Detection upon Frozen Vision and Language Models](https://arxiv.org/abs/2209.15639)|ICLR 2023|[Code](https://github.com/google-research/google-research/tree/master/fvlm)|
|[CondHead: Learning to Detect and Segment for Open Vocabulary Object Detection](https://arxiv.org/abs/2212.12130)|CVPR 2023|-|
|[Aligning Bag of Regions for Open-Vocabulary Object Detection](https://arxiv.org/abs/2302.13996)|CVPR 2023|[Code](https://github.com/wusize/ovdet)|
|[Region-Aware Pretraining for Open-Vocabulary Object Detection with Vision Transformers](https://arxiv.org/abs/2305.07011v1)|CVPR 2023|[Code](https://github.com/mcahny/rovit)|
|[Object-Aware Distillation Pyramid for Open-Vocabulary Object Detection](https://arxiv.org/abs/2303.05892)|CVPR 2023|[Code](https://github.com/LutingWang/OADP)|
|[CORA: Adapting CLIP for Open-Vocabulary Detection with Region Prompting and Anchor Pre-Matching](https://arxiv.org/abs/2303.13076v1)|CVPR 2023|[Code](https://github.com/tgxs002/CORA)|
|[DetCLIPv2: Scalable Open-Vocabulary Object Detection Pre-training via Word-Region Alignment](https://arxiv.org/abs/2304.04514v1)|CVPR 2023|-|
|[Detecting Everything in the Open World: Towards Universal Object Detection](https://arxiv.org/abs/2303.11749)|CVPR 2023|[Code](https://github.com/zhenyuw16/UniDetector)|
|[CapDet: Unifying Dense Captioning and Open-World Detection Pretraining](https://arxiv.org/abs/2303.02489)|CVPR 2023|-|
|[Building One-class Detector for Anything: Open-vocabulary Zero-shot OOD Detection Using Text-image Models](https://arxiv.org/abs/2305.17207)|arXiv 2023|[Code](https://github.com/gyhandy/One-Class-Anything)|
|[EdaDet: Open-Vocabulary Object Detection Using Early Dense Alignment](https://arxiv.org/pdf/2309.01151v1.pdf)|ICCV 2023|[Code](https://chengshiest.github.io/edadet)|
|[Improving Pseudo Labels for Open-Vocabulary Object Detection](https://arxiv.org/pdf/2308.06412.pdf)|CVPR 2024|-|
|[LLMs Meet VLMs: Boost Open Vocabulary Object Detection with Fine-grained Descriptors](https://arxiv.org/pdf/2402.04630.pdf)|ICLR 2024|-|
|[Ins-DetCLIP: Aligning Detection Model to Follow Human-Language Instruction](https://openreview.net/pdf?id=M0MF4t3hE9)|ICLR 2024|-|
|[Open-Vocabulary Object Detection via Language Hierarchy](https://arxiv.org/pdf/2410.20371)|NeurIPS 2024|–|
|[DitHub: A Modular Framework for Incremental Open-Vocabulary Object Detection](https://arxiv.org/pdf/2503.09271)|NeurIPS 2025|[Code](https://github.com/chiara-cap/DitHub)|

#### Knowledge Distillation for Semantic Segmentation

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[SSIW: Semantic Segmentation In-the-Wild Without Seeing Any Segmentation Examples](https://arxiv.org/abs/2112.03185)|arXiv 2021|-|
|[ReCo: Retrieve and Co-segment for Zero-shot Transfer](https://arxiv.org/abs/2206.07045)|NeurIPS 2022|[Code](https://github.com/NoelShin/reco)|
|[CLIMS: Cross Language Image Matching for Weakly Supervised Semantic Segmentation](https://arxiv.org/abs/2203.02668)|CVPR 2022|[Code](https://github.com/CVI-SZU/CLIMS)|
|[CLIPSeg: Image Segmentation Using Text and Image Prompts](https://arxiv.org/abs/2112.10003)|CVPR 2022|[Code](https://github.com/timojl/clipseg)|
|[ZegFormer: Decoupling Zero-Shot Semantic Segmentation](https://arxiv.org/abs/2112.07910)|CVPR 2022|[Code](https://github.com/dingjiansw101/ZegFormer)|
|[LSeg: Language-driven Semantic Segmentation](https://arxiv.org/abs/2201.03546)|ICLR 2022|[Code](https://github.com/isl-org/lang-seg)|
|[ZSSeg: A Simple Baseline for Open-Vocabulary Semantic Segmentation with Pre-trained Vision-language Model](https://arxiv.org/abs/2112.14757)|ECCV 2022|[Code](https://github.com/MendelXu/zsseg.baseline)|
|[OpenSeg: Scaling Open-Vocabulary Image Segmentation with Image-Level Labels](https://arxiv.org/abs/2112.12143)|ECCV 2022|[Code](https://github.com/tensorflow/tpu/tree/641c1ac6e26ed788327b973582cbfa297d7d31e7/models/official/detection/projects/openseg)|
|[Fusioner: Open-vocabulary Semantic Segmentation with Frozen Vision-Language Models](https://arxiv.org/abs/2210.15138)|BMVC 2022|[Code](https://github.com/chaofanma/Fusioner)|
|[OVSeg: Open-Vocabulary Semantic Segmentation with Mask-adapted CLIP](https://arxiv.org/abs/2210.04150)|CVPR 2023|[Code](https://github.com/facebookresearch/ov-seg)|
|[ZegCLIP: Towards Adapting CLIP for Zero-shot Semantic Segmentation](https://arxiv.org/abs/2212.03588)|CVPR 2023|[Code](https://github.com/ZiqinZhou66/ZegCLIP)|
|[CLIP is Also an Efficient Segmenter: A Text-Driven Approach for Weakly Supervised Semantic Segmentation](https://arxiv.org/abs/2212.09506)|CVPR 2023|[Code](https://github.com/linyq2117/CLIP-ES)|
|[FreeSeg: Unified, Universal and Open-Vocabulary Image Segmentation](https://arxiv.org/abs/2303.17225v1)|CVPR 2023|[Code](https://freeseg.github.io/)|
|[Mask-free OVIS: Open-Vocabulary Instance Segmentation without Manual Mask Annotations](https://arxiv.org/abs/2303.16891v1)|CVPR 2023|[Code](https://vibashan.github.io/ovis-web/)|
|[Exploring Open-Vocabulary Semantic Segmentation without Human Labels](https://arxiv.org/abs/2306.00450)|arXiv 2023|-|
|[Segment Anything is A Good Pseudo-label Generator for Weakly Supervised Semantic Segmentation](https://arxiv.org/abs/2305.01275)|arXiv 2023|-|
|[Segment Anything Model (SAM) Enhanced Pseudo Labels for Weakly Supervised Semantic Segmentation](https://arxiv.org/abs/2305.05803)|NeurIPS Workshop 2023|[Code](https://github.com/cskyl/SAM_WSSS)|
|[SegPrompt: Boosting Open-World Segmentation via Category-level Prompt Learning](https://arxiv.org/pdf/2308.06531v1.pdf)|ICCV 2023|[Code](https://github.com/aim-uofa/SegPrompt)|
|[ICPC: Instance-Conditioned Prompting with Contrastive Learning for Semantic Segmentation](https://arxiv.org/pdf/2308.07078.pdf)|arXiv 2023|-|
|[Convolutions Die Hard: Open-Vocabulary Segmentation with Single Frozen Convolutional CLIP](https://arxiv.org/pdf/2308.02487.pdf)|NeurIPS 2023|[Code](https://github.com/bytedance/fc-clip)|
|[Plug-and-Play, Dense-Label-Free Extraction of Open-Vocabulary Semantic Segmentation from Vision-Language Models](https://arxiv.org/abs/2311.17095)|CVPR 2024|-|
|[Relationship Prompt Learning is Enough for Open-Vocabulary Semantic Segmentation](https://papers.nips.cc/paper_files/paper/2024/file/8773cdaf02c5af3528e05f1cee816129-Paper-Conference.pdf)|NeurIPS 2024|-|
|[CLIPSelf: Vision Transformer Distills Itself for Open-Vocabulary Dense Prediction](https://arxiv.org/abs/2310.01403)|ICLR 2024|-|
|[OpenVIS: Open-vocabulary Video Instance Segmentation](https://arxiv.org/abs/2305.16835)|AAAI 2025|-|

#### Knowledge Distillation for Other Tasks

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[EXIF as Language: Learning Cross-Modal Associations Between Images and Camera Metadata](https://arxiv.org/abs/2301.04647)|CVPR 2023|[Code](https://hellomuffin.github.io/exif-as-language/)|
|[Controlling Vision-Language Models for Universal Image Restoration](https://arxiv.org/abs/2310.01018)|ICLR 2024|[Code](https://github.com/Algolzw/daclip-uir)|
|[FROSTER: Frozen CLIP Is A Strong Teacher for Open-Vocabulary Action Recognition](https://arxiv.org/pdf/2402.03241.pdf)|ICLR 2024|[Project](https://visual-ai.github.io/froster)|
|[AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection](https://arxiv.org/pdf/2310.18961.pdf)|ICLR 2024|[Code](https://github.com/zqhang/AnomalyCLIP)|

## Multimodal Large Language Models (MLLMs)

Generative VLMs that connect a vision encoder to a large language model and produce text (including box, mask or point tokens) conditioned on visual inputs.

### MLLM Architectures and Training

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)|NeurIPS 2022|-|
|[BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)|ICML 2023|[Code](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)|
|[LLaVA: Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)|NeurIPS 2023|[Project](https://llava-vl.github.io/)|
|[InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning](https://arxiv.org/abs/2305.06500)|NeurIPS 2023|[Code](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)|
|[Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond](https://arxiv.org/abs/2308.12966)|arXiv 2023|[Code](https://github.com/QwenLM/Qwen-VL)|
|[mPLUG-Owl: Modularization Empowers Large Language Models with Multimodality](https://arxiv.org/abs/2304.14178)|arXiv 2023|-|
|[Accelerating Pre-training of Multimodal LLMs via Chain-of-Sight](https://papers.nips.cc/paper_files/paper/2024/file/8a54a80ffc2834689ffdd0920202018e-Paper-Conference.pdf)|NeurIPS 2024|[Project](https://chain-of-sight.github.io/)|
|[InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks](https://arxiv.org/abs/2312.14238)|CVPR 2024|[Code](https://github.com/OpenGVLab/InternVL)|
|[VILA: On Pre-training for Visual Language Models](https://arxiv.org/abs/2312.07533)|CVPR 2024|-|
|[MMICL: Empowering Vision-language Model with Multi-Modal In-Context Learning](https://arxiv.org/abs/2309.07915)|ICLR 2024|[Code](https://github.com/PKUnlp-icler/MIC)|
|[MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language Models](https://arxiv.org/abs/2304.10592)|ICLR 2024|[Code](https://github.com/Vision-CAIR/MiniGPT-4)|
|[LLaVA-1.5: Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)|CVPR 2024|[Project](https://llava-vl.github.io/)|
|[Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs](https://arxiv.org/abs/2406.16860)|NeurIPS 2024|[Project](https://cambrian-mllm.github.io/)|
|[Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)|arXiv 2024|[Code](https://github.com/QwenLM/Qwen2-VL)|
|[InternVL2.5: Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling](https://arxiv.org/abs/2412.05271)|arXiv 2024|[Code](https://github.com/OpenGVLab/InternVL)|
|[Idefics2: What matters when building vision-language models?](https://arxiv.org/abs/2405.02246)|NeurIPS 2024|-|
|[MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training](https://arxiv.org/abs/2403.09611)|ECCV 2024|-|
|[DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding](https://arxiv.org/abs/2412.10302)|arXiv 2024|[Code](https://github.com/deepseek-ai/deepseek-vl2)|
|[CogVLM: Visual Expert for Pretrained Language Models](https://arxiv.org/abs/2311.03079)|NeurIPS 2024|-|
|[Monkey: Image Resolution and Text Label Are Important Things for Large Multi-modal Models](https://arxiv.org/abs/2311.06607)|CVPR 2024|-|
|[LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/abs/2408.03326)|TMLR 2025|[Project](https://llava-vl.github.io/blog/2024-08-05-llava-onevision/)|
|[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)|arXiv 2025|[Code](https://github.com/QwenLM/Qwen2.5-VL)|
|[InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models](https://arxiv.org/abs/2504.10479)|arXiv 2025|[Code](https://github.com/OpenGVLab/InternVL)|
|[Eagle: Exploring The Design Space for Multimodal LLMs with Mixture of Encoders](https://arxiv.org/abs/2408.15998)|ICLR 2025|[Code](https://github.com/nvlabs/eagle)|
|[InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency](https://arxiv.org/abs/2508.18265)|arXiv 2025|[Project](https://chat.intern-ai.org.cn/)|

### MLLM Alignment and Reasoning

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Silkie: Preference Distillation for Large Visual Language Models](https://arxiv.org/abs/2312.10665)|arXiv 2023|-|
|[Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning](https://arxiv.org/pdf/2306.14565.pdf)|ICLR 2024|[Code](https://fuxiaoliu.github.io/LRV/)|
|[RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_RLHF-V_Towards_Trustworthy_MLLMs_via_Behavior_Alignment_from_Fine-grained_Correctional_CVPR_2024_paper.pdf)|CVPR 2024|[Code](https://github.com/RLHF-V/RLHF-V)|
|[LLaVA-RLHF: Aligning Large Multimodal Models with Factually Augmented RLHF](https://arxiv.org/abs/2309.14525)|ACL Findings 2024|[Project](https://llava-rlhf.github.io/)|
|[POVID: Aligning Modalities in Vision Large Language Models via Preference Fine-tuning](https://arxiv.org/abs/2402.11411)|arXiv 2024|[Code](https://github.com/yiyangzhou/povid)|
|[InternVL-MPO: Enhancing the Reasoning Ability of Multimodal Large Language Models via Mixed Preference Optimization](https://arxiv.org/abs/2411.10442)|arXiv 2024|-|
|[Multimodal Chain-of-Thought Reasoning in Language Models](https://arxiv.org/abs/2302.00923)|TMLR 2024|[Code](https://github.com/amazon-science/mm-cot)|
|[Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning](https://arxiv.org/abs/2403.16999)|NeurIPS 2024|-|
|[Woodpecker: Hallucination Correction for Multimodal Large Language Models](https://arxiv.org/abs/2310.16045)|SCIS 2024|[Code](https://github.com/bradyfu/woodpecker)|
|[VCD: Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922)|CVPR 2024|[Code](https://github.com/damo-nlp-sg/vcd)|
|[OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation](https://arxiv.org/abs/2311.17911)|CVPR 2024|-|
|[RLAIF-V: Aligning MLLMs through Open-Source AI Feedback for Super GPT-4V Trustworthiness](https://arxiv.org/abs/2405.17220)|CVPR 2025|[Code](https://github.com/RLHF-V/RLAIF-V)|
|[Visual-RFT: Visual Reinforcement Fine-Tuning](https://arxiv.org/abs/2503.01785)|ICCV 2025|[Code](https://github.com/Liuziyu77/Visual-RFT)|
|[MM-RLHF: The Next Step Forward in Multimodal LLM Alignment](https://arxiv.org/abs/2502.10391)|ICML 2025|[Code](https://github.com/yfzhang114/MM-RLHF)|
|[LLaVA-CoT: Let Vision Language Models Reason Step-by-Step](https://arxiv.org/abs/2411.10440)|ICCV 2025|[Code](https://github.com/PKU-YuanGroup/LLaVA-CoT)|
|[R1-Onevision: Advancing Generalized Multimodal Reasoning through Cross-Modal Formalization](https://arxiv.org/abs/2503.10615)|ICCV 2025|-|
|[MM-Eureka: Exploring the Frontiers of Multimodal Reasoning with Rule-based Reinforcement Learning](https://arxiv.org/abs/2503.07365)|arXiv 2025|[Code](https://github.com/ModalMinds/MM-EUREKA)|
|[VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model](https://arxiv.org/abs/2504.07615)|arXiv 2025|[Code](https://github.com/om-ai-lab/VLM-R1)|
|[Insight-V: Exploring Long-Chain Visual Reasoning with Multimodal Large Language Models](https://arxiv.org/abs/2411.14432)|CVPR 2025|[Code](https://github.com/dongyh20/insight-v)|
|[Mulberry: Empowering MLLM with o1-like Reasoning and Reflection via Collective Monte Carlo Tree Search](https://arxiv.org/abs/2412.18319)|NeurIPS 2025|[Code](https://github.com/hjyao00/mulberry)|
|[R1-VL: Learning to Reason with Multimodal Large Language Models via Step-wise Group Relative Policy Optimization](https://arxiv.org/abs/2503.12937)|ICCV 2025|[Code](https://github.com/jingyi0000/R1-VL)|
|[Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models](https://arxiv.org/abs/2503.06749)|ICLR 2026|[Code](https://github.com/Osilly/Vision-R1)|

### MLLMs for Vision Tasks

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Shikra: Unleashing Multimodal LLM's Referential Dialogue Magic](https://arxiv.org/abs/2306.15195)|arXiv 2023|[Code](https://github.com/shikras/shikra)|
|[VisionLLM: Large Language Model is also an Open-Ended Decoder for Vision-Centric Tasks](https://arxiv.org/abs/2305.11175)|NeurIPS 2023|[Code](https://github.com/opengvlab/interngpt)|
|[MiniGPT-v2: large language model as a unified interface for vision-language multi-task learning](https://arxiv.org/abs/2310.09478)|arXiv 2023|[Code](https://github.com/Vision-CAIR/MiniGPT-4)|
|[DetGPT: Detect What You Need via Reasoning](https://arxiv.org/abs/2305.14167)|EMNLP 2023|[Code](https://github.com/optimalscale/detgpt)|
|[Leveraging Hallucinations to Reduce Manual Prompt Dependency in Promptable Segmentation](https://papers.nips.cc/paper_files/paper/2024/file/c1e1ad233411e25b54bb5df3a0576c2c-Paper-Conference.pdf)|NeurIPS 2024|[Project](https://lwpyh.github.io/ProMaC/)|
|[ControlMLLM: Training-Free Visual Prompt Learning for Multimodal Large Language Models](https://papers.nips.cc/paper_files/paper/2024/file/4fd96b997454b5b02698595df70fccaf-Paper-Conference.pdf)|NeurIPS 2024|[Code](https://github.com/mrwu-mac/ControlMLLM)|
|[RegionGPT: Towards Region Understanding Vision Language Model](https://arxiv.org/pdf/2403.02330v1.pdf)|CVPR 2024|[Code](https://guoqiushan.github.io/regiongpt.github.io/)|
|[Kosmos-2: Grounding Multimodal Large Language Models to the World](https://arxiv.org/abs/2306.14824)|ICLR 2024|[Code](https://github.com/microsoft/unilm/tree/master/kosmos-2)|
|[LISA: Reasoning Segmentation via Large Language Model](https://arxiv.org/abs/2308.00692)|CVPR 2024|[Code](https://github.com/dvlab-research/LISA)|
|[Ferret: Refer and Ground Anything Anywhere at Any Granularity](https://arxiv.org/abs/2310.07704)|ICLR 2024|[Code](https://github.com/apple/ml-ferret)|
|[GLaMM: Pixel Grounding Large Multimodal Model](https://arxiv.org/abs/2311.03356)|CVPR 2024|[Code](https://github.com/mbzuai-oryx/groundingLMM)|
|[PixelLM: Pixel Reasoning with Large Multimodal Model](https://arxiv.org/abs/2312.02228)|CVPR 2024|[Code](https://github.com/maverickren/pixellm)|
|[VisionLLM v2: An End-to-End Generalist Multimodal Large Language Model for Hundreds of Vision-Language Tasks](https://arxiv.org/abs/2406.08394)|NeurIPS 2024|-|
|[Groma: Localized Visual Tokenization for Grounding Multimodal Large Language Models](https://arxiv.org/abs/2404.13013)|ECCV 2024|[Code](https://github.com/FoundationVision/Groma)|
|[Griffon: Spelling out All Object Locations at Any Granularity with Large Language Models](https://arxiv.org/abs/2311.14552)|ECCV 2024|-|
|[Ferret-v2: An Improved Baseline for Referring and Grounding with Large Language Models](https://arxiv.org/abs/2404.07973)|COLM 2024|-|
|[Osprey: Pixel Understanding with Visual Instruction Tuning](https://arxiv.org/abs/2312.10032)|CVPR 2024|[Code](https://github.com/circleradon/osprey)|
|[OMG-LLaVA: Bridging Image-level, Object-level, Pixel-level Reasoning and Understanding](https://arxiv.org/abs/2406.19389)|NeurIPS 2024|-|
|[Contextual Object Detection with Multimodal Large Language Models](https://arxiv.org/abs/2305.18279)|IJCV 2025|[Code](https://github.com/yuhangzang/ContextDET)|
|[Seg-Zero: Reasoning-Chain Guided Segmentation via Cognitive Reinforcement](https://arxiv.org/abs/2503.06520)|arXiv 2025|[Code](https://github.com/dvlab-research/Seg-Zero)|
|[FreeRet: MLLMs as Training-Free Retrievers](https://proceedings.mlr.press/v306/zhu26ba.html)|ICML 2026|[Code](https://github.com/MCG-NJU/FreeRet)|
|[Sa2VA: Marrying SAM2 with MLLM for Dense Grounded Understanding of Images and Videos](https://arxiv.org/abs/2501.04001)|TPAMI 2026|[Code](https://github.com/magic-research/Sa2VA)|

### Video MLLMs

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Video-LLaMA: An Instruction-tuned Audio-Visual Language Model for Video Understanding](https://arxiv.org/abs/2306.02858)|EMNLP 2023|[Code](https://github.com/damo-nlp-sg/video-llama)|
|[Video-ChatGPT: Towards Detailed Video Understanding via Large Vision and Language Models](https://arxiv.org/abs/2306.05424)|ACL 2024|[Code](https://github.com/mbzuai-oryx/Video-ChatGPT)|
|[Video-LLaVA: Learning United Visual Representation by Alignment Before Projection](https://arxiv.org/abs/2311.10122)|EMNLP 2024|[Code](https://github.com/PKU-YuanGroup/Video-LLaVA)|
|[LLaMA-VID: An Image is Worth 2 Tokens in Large Language Models](https://arxiv.org/abs/2311.17043)|ECCV 2024|[Code](https://github.com/dvlab-research/llama-vid)|
|[Chat-UniVi: Unified Visual Representation Empowers Large Language Models with Image and Video Understanding](https://arxiv.org/abs/2311.08046)|CVPR 2024|-|
|[TimeChat: A Time-sensitive Multimodal Large Language Model for Long Video Understanding](https://arxiv.org/abs/2312.02051)|CVPR 2024|[Code](https://github.com/lntzm/cvpr24track-longvideo)|
|[VideoLLaMA 2: Advancing Spatial-Temporal Modeling and Audio Understanding in Video-LLMs](https://arxiv.org/abs/2406.07476)|arXiv 2024|[Code](https://github.com/damo-nlp-sg/videollama2)|
|[InternVideo2: Scaling Foundation Models for Multimodal Video Understanding](https://arxiv.org/abs/2403.15377)|ECCV 2024|[Code](https://github.com/opengvlab/internvideo2)|
|[MovieChat: From Dense Token to Sparse Memory for Long Video Understanding](https://arxiv.org/abs/2307.16449)|CVPR 2024|[Code](https://github.com/rese1f/MovieChat)|
|[VideoChat: Chat-Centric Video Understanding](https://arxiv.org/abs/2305.06355)|SCIS 2025|[Code](https://github.com/opengvlab/ask-anything)|
|[LongVA: Long Context Transfer from Language to Vision](https://arxiv.org/abs/2406.16852)|TMLR 2025|[Code](https://github.com/evolvinglmms-lab/longva)|
|[LLaVA-Video: Video Instruction Tuning With Synthetic Data](https://arxiv.org/abs/2410.02713)|TMLR 2025|-|
|[VideoLLaMA 3: Frontier Multimodal Foundation Models for Image and Video Understanding](https://arxiv.org/abs/2501.13106)|arXiv 2025|[Code](https://github.com/DAMO-NLP-SG/VideoLLaMA3)|
|[LongVILA: Scaling Long-Context Visual Language Models for Long Videos](https://arxiv.org/abs/2408.10188)|ICLR 2025|-|
|[Video-R1: Reinforcing Video Reasoning in MLLMs](https://arxiv.org/abs/2503.21776)|NeurIPS 2025|[Code](https://github.com/tulerfeng/Video-R1)|
|[VideoChat3: Fully Open Video MLLM for Efficient and Generalist Video Understanding](https://arxiv.org/abs/2607.14935)|arXiv 2026|[Code](https://github.com/MCG-NJU/VideoChat3)|
|[VideoJev: System One Model for Video Understanding and Interaction](https://arxiv.org/abs/2610.18615)|arXiv 2026|[Code](https://github.com/MCG-NJU/VideoJev)|
|[Video-o3: Native Interleaved Clue Seeking for Long Video Multi-Hop Reasoning](https://proceedings.mlr.press/v306/zeng26y.html)|ICML 2026|[Code](https://github.com/MCG-NJU/Video-o3)|

### Efficient MLLMs

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[MobileVLM: A Fast, Strong and Open Vision Language Assistant for Mobile Devices](https://arxiv.org/abs/2312.16886)|arXiv 2023|[Code](https://github.com/Meituan-AutoML/MobileVLM)|
|[TinyLLaVA: A Framework of Small-scale Large Multimodal Models](https://arxiv.org/abs/2402.14289)|arXiv 2024|[Code](https://github.com/TinyLLaVA/TinyLLaVA_Factory)|
|[FastV: An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models](https://arxiv.org/abs/2403.06764)|ECCV 2024|[Code](https://github.com/pkunlp-icler/FastV)|
|[MobileVLM V2: Faster and Stronger Baseline for Vision Language Model](https://arxiv.org/abs/2402.03766)|arXiv 2024|-|
|[MiniCPM-V: A GPT-4V Level MLLM on Your Phone](https://arxiv.org/abs/2408.01800)|arXiv 2024|-|
|[LLaVA-Phi: Efficient Multi-Modal Assistant with Small Language Model](https://arxiv.org/abs/2401.02330)|ACM MM Workshop 2024|[Code](https://github.com/zhuyiche/llava-phi)|
|[Bunny: Efficient Multimodal Learning from Data-centric Perspective](https://arxiv.org/abs/2402.11530)|arXiv 2024|-|
|[LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models](https://arxiv.org/abs/2403.15388)|ICCV 2025|[Project](https://llava-prumerge.github.io/)|
|[SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference](https://arxiv.org/abs/2410.04417)|ICML 2025|[Code](https://github.com/gumpest/sparsevlms)|
|[PyramidDrop: Accelerating Your Large Vision-Language Models via Pyramid Visual Redundancy Reduction](https://arxiv.org/abs/2410.17247)|CVPR 2025|[Code](https://github.com/cooperx521/pyramiddrop)|
|[VisionZip: Longer is Better but Not Necessary in Vision Language Models](https://arxiv.org/abs/2412.04467)|CVPR 2025|[Code](https://github.com/dvlab-research/visionzip)|
|[TokenPacker: Efficient Visual Projector for Multimodal LLM](https://arxiv.org/abs/2407.02392)|IJCV 2025|[Code](https://github.com/circleradon/tokenpacker)|
|[Matryoshka Multimodal Models](https://arxiv.org/abs/2405.17430)|ICLR 2025|[Code](https://github.com/mu-cai/matryoshka-mm)|
|[LLaVA-Mini: Efficient Image and Video Large Multimodal Models with One Vision Token](https://arxiv.org/abs/2501.03895)|ICLR 2025|[Code](https://github.com/ictnlp/llava-mini)|
|[SmolVLM: Redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299)|COLM 2025|[Project](https://huggingface.co/collections/HuggingFaceTB/smolvlm2-smallest-video-lm-ever-67ab6b5e84bf8aaa60cb17c7)|
|[FastVLM: Efficient Vision Encoding for Vision Language Models](https://arxiv.org/abs/2412.13303)|CVPR 2025|[Code](https://github.com/apple/ml-fastvlm)|
|[MoE-LLaVA: Mixture of Experts for Large Vision-Language Models](https://arxiv.org/abs/2401.15947)|TMM 2026|-|

## Vision-Language-Action Models (VLAs)

Embodied VLMs that map visual observations and language instructions to robot actions.

### VLA Architectures

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Gato: A Generalist Agent](https://arxiv.org/abs/2205.06175)|TMLR 2022|-|
|[RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817)|RSS 2023|[Project](https://robotics-transformer1.github.io/)|
|[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)|CoRL 2023|[Project](https://robotics-transformer2.github.io/)|
|[VIMA: General Robot Manipulation with Multimodal Prompts](https://arxiv.org/abs/2210.03094)|ICML 2023|[Code](https://github.com/vimalabs/VIMABench)|
|[RoboFlamingo: Vision-Language Foundation Models as Effective Robot Imitators](https://arxiv.org/abs/2311.01378)|ICLR 2024|[Project](https://roboflamingo.github.io/)|
|[GR-1: Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation](https://arxiv.org/abs/2312.13139)|ICLR 2024|[Project](https://gr1-manipulation.github.io/)|
|[Octo: An Open-Source Generalist Robot Policy](https://arxiv.org/abs/2405.12213)|RSS 2024|[Project](https://octo-models.github.io/)|
|[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)|CoRL 2024|[Project](https://openvla.github.io/)|
|[CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation](https://arxiv.org/abs/2411.19650)|arXiv 2024|[Project](https://cogact.github.io/)|
|[RoboMamba: Efficient Vision-Language-Action Model for Robotic Reasoning and Manipulation](https://arxiv.org/abs/2406.04339)|NeurIPS 2024|-|
|[GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge for Robot Manipulation](https://arxiv.org/abs/2410.06158)|arXiv 2024|-|
|[π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)|RSS 2025|[Code](https://github.com/Physical-Intelligence/openpi)|
|[RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation](https://arxiv.org/abs/2410.07864)|ICLR 2025|[Project](https://rdt-robotics.github.io/rdt-robotics/)|
|[GR00T N1: An Open Foundation Model for Generalist Humanoid Robots](https://arxiv.org/abs/2503.14734)|arXiv 2025|[Code](https://github.com/NVIDIA/Isaac-GR00T)|
|[SpatialVLA: Exploring Spatial Representations for Visual-Language-Action Model](https://arxiv.org/abs/2501.15830)|RSS 2025|[Code](https://github.com/SpatialVLA/SpatialVLA)|
|[DexVLA: Vision-Language Model with Plug-In Diffusion Expert for General Robot Control](https://arxiv.org/abs/2502.05855)|CoRL 2025|-|
|[Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models](https://arxiv.org/abs/2502.19417)|ICML 2025|[Project](https://www.pi.website/research/hirobot)|
|[UniVLA: Learning to Act Anywhere with Task-centric Latent Actions](https://arxiv.org/abs/2505.06111)|RSS 2025|[Code](https://github.com/OpenDriveLab/UniVLA)|
|[Gemini Robotics: Bringing AI into the Physical World](https://arxiv.org/abs/2503.20020)|arXiv 2025|-|
|[LLaRA: Supercharging Robot Learning Data for Vision-Language Policy](https://arxiv.org/abs/2406.20095)|ICLR 2025|[Code](https://github.com/LostXine/LLaRA)|
|[Magma: A Foundation Model for Multimodal AI Agents](https://arxiv.org/abs/2502.13130)|CVPR 2025|[Code](https://github.com/microsoft/Magma)|
|[SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844)|arXiv 2025|[Code](https://github.com/huggingface/lerobot)|
|[HybridVLA: Collaborative Diffusion and Autoregression in a Unified Vision-Language-Action Model](https://arxiv.org/abs/2503.10631)|ICLR 2026|-|

### VLA Training and Action Representation

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[ECoT: Robotic Control via Embodied Chain-of-Thought Reasoning](https://arxiv.org/abs/2407.08693)|CoRL 2024|-|
|[HPT: Scaling Proprioceptive-Visual Learning with Heterogeneous Pre-trained Transformers](https://arxiv.org/abs/2409.20537)|NeurIPS 2024|[Code](https://github.com/liruiw/lerobot)|
|[CrossFormer: Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aviation](https://arxiv.org/abs/2408.11812)|CoRL 2024|[Code](https://github.com/rail-berkeley/crossformer)|
|[RT-Trajectory: Robotic Task Generalization via Hindsight Trajectory Sketches](https://arxiv.org/abs/2311.01977)|ICLR 2024|-|
|[RT-H: Action Hierarchies Using Language](https://arxiv.org/abs/2403.01823)|RSS 2024|-|
|[GRAPE: Generalizing Robot Policy via Preference Alignment](https://arxiv.org/abs/2411.19309)|arXiv 2024|-|
|[TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation](https://arxiv.org/abs/2409.12514)|RA-L 2025|[Project](https://tiny-vla.github.io/)|
|[FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://arxiv.org/abs/2501.09747)|RSS 2025|[Project](https://www.pi.website/research/fast)|
|[π0.5: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054)|CoRL 2025|[Project](https://www.pi.website/blog/pi05)|
|[OpenVLA-OFT: Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success](https://arxiv.org/abs/2502.19645)|RSS 2025|[Code](https://github.com/moojink/openvla-oft)|
|[CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models](https://arxiv.org/abs/2503.22020)|CVPR 2025|[Project](https://cot-vla.github.io/)|
|[Knowledge Insulating Vision-Language-Action Models: Train Fast, Run Fast, Generalize Better](https://arxiv.org/abs/2505.23705)|NeurIPS 2025|-|
|[LAPA: Latent Action Pretraining from Videos](https://arxiv.org/abs/2410.11758)|ICLR 2025|-|
|[Data Scaling Laws in Imitation Learning for Robotic Manipulation](https://arxiv.org/abs/2410.18647)|ICLR 2025|[Code](https://github.com/Fanqi-Lin/Data-Scaling-Laws)|
|[VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning](https://arxiv.org/abs/2505.18719)|IROS 2026|[Code](https://github.com/guanxinglu/vlarl)|

### Embodied Reasoning and Planning

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[SayCan: Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://arxiv.org/abs/2204.01691)|CoRL 2022|[Project](https://say-can.github.io/)|
|[Inner Monologue: Embodied Reasoning through Planning with Language Models](https://arxiv.org/abs/2207.05608)|CoRL 2022|-|
|[PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378)|ICML 2023|[Project](https://palm-e.github.io/)|
|[VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models](https://arxiv.org/abs/2307.05973)|CoRL 2023|[Project](https://voxposer.github.io/)|
|[Code as Policies: Language Model Programs for Embodied Control](https://arxiv.org/abs/2209.07753)|ICRA 2023|-|
|[ProgPrompt: Generating Situated Robot Task Plans using Large Language Models](https://arxiv.org/abs/2209.11302)|ICRA 2023|-|
|[EmbodiedGPT: Vision-Language Pre-Training via Embodied Chain of Thought](https://arxiv.org/abs/2305.15021)|NeurIPS 2023|-|
|[LLM-Planner: Few-Shot Grounded Planning for Embodied Agents with Large Language Models](https://arxiv.org/abs/2212.04088)|ICCV 2023|-|
|[3D-VLA: A 3D Vision-Language-Action Generative World Model](https://arxiv.org/abs/2403.09631)|ICML 2024|[Project](https://vis-www.cs.umass.edu/3dvla/)|
|[RoboPoint: A Vision-Language Model for Spatial Affordance Prediction for Robotics](https://arxiv.org/abs/2406.10721)|CoRL 2024|-|
|[MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting](https://arxiv.org/abs/2403.03174)|RSS 2024|-|
|[ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation](https://arxiv.org/abs/2409.01652)|CoRL 2024|-|
|[SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities](https://arxiv.org/abs/2401.12168)|CVPR 2024|-|
|[RoboBrain: A Unified Brain Model for Robotic Manipulation from Abstract to Concrete](https://arxiv.org/abs/2502.21257)|CVPR 2025|-|
|[Cosmos-Reason1: From Physical Common Sense To Embodied Reasoning](https://arxiv.org/abs/2503.15558)|arXiv 2025|[Code](https://github.com/nvidia-cosmos/cosmos-reason1)|

## Emerging Topics

### Agentic MLLMs

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Visual ChatGPT: Talking, Drawing and Editing with Visual Foundation Models](https://arxiv.org/abs/2303.04671)|arXiv 2023|[Code](https://github.com/microsoft/taskmatrix)|
|[MM-REACT: Prompting ChatGPT for Multimodal Reasoning and Action](https://arxiv.org/abs/2303.11381)|arXiv 2023|[Code](https://github.com/microsoft/MM-REACT)|
|[ViperGPT: Visual Inference via Python Execution for Reasoning](https://arxiv.org/abs/2303.08128)|ICCV 2023|[Code](https://github.com/cvlab-columbia/viper)|
|[Visual Programming: Compositional visual reasoning without training](https://arxiv.org/abs/2211.11559)|CVPR 2023|[Code](https://github.com/allenai/visprog)|
|[HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face](https://arxiv.org/abs/2303.17580)|NeurIPS 2023|-|
|[LLaVA-Plus: Learning to Use Tools for Creating Multimodal Agents](https://arxiv.org/abs/2311.05437)|ECCV 2024|[Code](https://github.com/LLaVA-VL/LLaVA-Plus-Codebase)|
|[SeeAct: GPT-4V(ision) is a Generalist Web Agent, if Grounded](https://arxiv.org/abs/2401.01614)|ICML 2024|[Code](https://github.com/osu-nlp-group/seeact)|
|[CogAgent: A Visual Language Model for GUI Agents](https://arxiv.org/abs/2312.08914)|CVPR 2024|[Code](https://github.com/thudm/cogvlm)|
|[Mobile-Agent: Autonomous Multi-Modal Mobile Device Agent with Visual Perception](https://arxiv.org/abs/2401.16158)|ICLR Workshop 2024|-|
|[SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents](https://arxiv.org/abs/2401.10935)|ACL 2024|-|
|[V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs](https://arxiv.org/abs/2312.14135)|CVPR 2024|-|
|[Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models](https://arxiv.org/abs/2406.09403)|NeurIPS 2024|-|
|[A Survey on Agentic Multimodal Large Language Models](https://arxiv.org/abs/2510.10991)|arXiv 2025|[Code](https://github.com/HJYao00/Awesome-Agentic-MLLMs)|
|[AppAgent: Multimodal Agents as Smartphone Users](https://arxiv.org/abs/2312.13771)|CHI 2025|-|
|[UI-TARS: Pioneering Automated GUI Interaction with Native Agents](https://arxiv.org/abs/2501.12326)|arXiv 2025|-|
|[OS-ATLAS: A Foundation Action Model for Generalist GUI Agents](https://arxiv.org/abs/2410.23218)|ICLR 2025|[Code](https://github.com/OS-Copilot/OS-Atlas)|
|[ShowUI: One Vision-Language-Action Model for GUI Visual Agent](https://arxiv.org/abs/2411.17465)|CVPR 2025|[Code](https://github.com/showlab/ShowUI)|
|[DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning](https://arxiv.org/abs/2505.14362)|ICLR 2026|-|

### Unified Understanding and Generation

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[Unified Language-Vision Pretraining in LLM with Dynamic Discrete Visual Tokenization](https://arxiv.org/abs/2309.04669)|ICLR 2024|[Code](https://github.com/jy0205/LaVIT)|
|[Emu: Generative Pretraining in Multimodality](https://arxiv.org/abs/2307.05222)|ICLR 2024|[Code](https://github.com/baaivision/Emu)|
|[Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818)|arXiv 2024|[Code](https://github.com/facebookresearch/chameleon)|
|[Emu2: Generative Multimodal Models are In-Context Learners](https://arxiv.org/abs/2312.13286)|CVPR 2024|[Code](https://github.com/baaivision/emu)|
|[Emu3: Next-Token Prediction is All You Need](https://arxiv.org/abs/2409.18869)|arXiv 2024|[Code](https://github.com/baaivision/emu3)|
|[SEED-LLaMA: Making LLaMA SEE and Draw with SEED Tokenizer](https://arxiv.org/abs/2310.01218)|ICLR 2024|-|
|[DreamLLM: Synergistic Multimodal Comprehension and Creation](https://arxiv.org/abs/2309.11499)|ICLR 2024|[Code](https://github.com/RunpeiDong/DreamLLM)|
|[NExT-GPT: Any-to-Any Multimodal LLM](https://arxiv.org/abs/2309.05519)|ICML 2024|[Code](https://github.com/NExT-GPT/NExT-GPT)|
|[Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model](https://arxiv.org/abs/2408.11039)|ICLR 2025|-|
|[Show-o: One Single Transformer to Unify Multimodal Understanding and Generation](https://arxiv.org/abs/2408.12528)|ICLR 2025|[Code](https://github.com/showlab/Show-o)|
|[Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation](https://arxiv.org/abs/2410.13848)|CVPR 2025|[Code](https://github.com/deepseek-ai/Janus)|
|[Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling](https://arxiv.org/abs/2501.17811)|arXiv 2025|-|
|[VILA-U: a Unified Foundation Model Integrating Visual Understanding and Generation](https://arxiv.org/abs/2409.04429)|ICLR 2025|[Code](https://github.com/mit-han-lab/vila-u)|
|[MetaMorph: Multimodal Understanding and Generation via Instruction Tuning](https://arxiv.org/abs/2412.14164)|ICCV 2025|-|
|[BAGEL: Emerging Properties in Unified Multimodal Pretraining](https://arxiv.org/abs/2505.14683)|arXiv 2025|[Project](https://bagel-ai.org/)|
|[BLIP3-o: A Family of Fully Open Unified Multimodal Models-Architecture, Training and Dataset](https://arxiv.org/abs/2505.09568)|arXiv 2025|[Code](https://github.com/JiuhaiChen/BLIP3o)|
|[JanusFlow: Harmonizing Autoregression and Rectified Flow for Unified Multimodal Understanding and Generation](https://arxiv.org/abs/2411.07975)|CVPR 2025|[Code](https://github.com/deepseek-ai/janus)|
|[Transfer between Modalities with MetaQueries](https://arxiv.org/abs/2504.06256)|arXiv 2025|-|

### Vision-Language World Models

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[GAIA-1: A Generative World Model for Autonomous Driving](https://arxiv.org/abs/2309.17080)|arXiv 2023|-|
|[UniPi: Learning Universal Policies via Text-Guided Video Generation](https://arxiv.org/abs/2302.00111)|NeurIPS 2023|-|
|[UniSim: Learning Interactive Real-World Simulators](https://arxiv.org/abs/2310.06114)|ICLR 2024|[Project](https://universal-simulator.github.io/unisim/)|
|[Genie: Generative Interactive Environments](https://arxiv.org/abs/2402.15391)|ICML 2024|[Code](https://github.com/1x-technologies/1xgpt)|
|[Video as the New Language for Real-World Decision Making](https://arxiv.org/abs/2402.17139)|ICML 2024|-|
|[iVideoGPT: Interactive VideoGPTs are Scalable World Models](https://arxiv.org/abs/2405.15223)|NeurIPS 2024|[Code](https://github.com/thuml/iVideoGPT)|
|[Pandora: Towards General World Model with Natural Language Actions and Video States](https://arxiv.org/abs/2406.09455)|arXiv 2024|[Code](https://github.com/maitrix-org/Pandora)|
|[Vista: A Generalizable Driving World Model with High Fidelity and Versatile Controllability](https://arxiv.org/abs/2405.17398)|NeurIPS 2024|[Code](https://github.com/opendrivelab/vista)|
|[RoboDreamer: Learning Compositional World Models for Robot Imagination](https://arxiv.org/abs/2404.12377)|ICML 2024|-|
|[AVDC: Learning to Act from Actionless Videos through Dense Correspondences](https://arxiv.org/abs/2310.08576)|ICLR 2024|[Code](https://github.com/flow-diffusion/avdc)|
|[Cosmos World Foundation Model Platform for Physical AI](https://arxiv.org/abs/2501.03575)|arXiv 2025|[Code](https://github.com/nvidia-cosmos)|
|[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)|arXiv 2025|[Code](https://github.com/facebookresearch/vjepa2)|
|[IRASim: A Fine-Grained World Model for Robot Manipulation](https://arxiv.org/abs/2406.14540)|ICCV 2025|-|
|[Unified Video Action Model](https://arxiv.org/abs/2503.00200)|RSS 2025|[Code](https://github.com/ShuangLI59/unified_video_action)|
|[Ψ-0.6: Adaptive Streams of Thought in a Unified Vision-Language World Model](https://arxiv.org/abs/2610.32177)|arXiv 2026|[Project](https://github.com/neuroailab/psi-0.6)|

### VLMs and Synthetic Data

| Paper | Published in | Code/Project |
|---|:---:|:---:|
|[StableRep: Synthetic Images from Text-to-Image Models Make Strong Visual Representation Learners](https://arxiv.org/abs/2306.00984)|NeurIPS 2023|[Code](https://github.com/google-research/syn-rep-learn)|
|[SynthCLIP: Are We Ready for a Fully Synthetic CLIP Training?](https://arxiv.org/abs/2402.01832)|arXiv 2024|[Code](https://github.com/hammoudhasan/synthclip)|
|[VeCLIP: Improving CLIP Training via Visual-enriched Captions](https://arxiv.org/abs/2310.07699)|ECCV 2024|-|
|[Synth²: Boosting Visual-Language Models with Synthetic Captions and Image Embeddings](https://arxiv.org/abs/2403.07750)|arXiv 2024|-|
|[Genixer: Empowering Multimodal Large Language Models as a Powerful Data Generator](https://arxiv.org/abs/2312.06731)|ECCV 2024|[Code](https://github.com/zhaohengyuan1/genixer)|
|[DreamLIP: Language-Image Pre-training with Long Captions](https://arxiv.org/abs/2403.17007)|ECCV 2024|[Code](https://github.com/zyf0619sjtu/DreamLIP)|
|[Scaling Laws of Synthetic Images for Model Training ... for Now](https://arxiv.org/abs/2312.04567)|CVPR 2024|-|
|[Synthetic Visual Genome](https://arxiv.org/pdf/2506.07643)|CVPR 2025|-|
|[A Survey on Bridging VLMs and Synthetic Data](https://openreview.net/pdf?id=ThjDCZOljE)|OpenReview 2025|[Code](https://github.com/mghiasvand1/Awesome-VLM-Synthetic-Data)|
|[Enhancing Vision-Language Compositional Understanding with Multimodal Synthetic Data](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Enhancing_Vision-Language_Compositional_Understanding_with_Multimodal_Synthetic_Data_CVPR_2025_paper.pdf)|CVPR 2025|-|
|[Synthetic Data is an Elegant GIFT for Continual Vision-Language Models](https://arxiv.org/pdf/2503.04229v1)|CVPR 2025|[Code](https://github.com/Luo-Jiaming/GIFT_CL)|
|[Recap-DataComp-1B: What If We Recaption Billions of Web Images with LLaMA-3?](https://arxiv.org/abs/2406.08478)|ICML 2025|[Code](https://github.com/UCSC-VLAA/Recap-DataComp-1B)|
|[SynthVLM: Towards High-Quality and Efficient Synthesis of Image-Caption Datasets for Vision-Language Models](https://arxiv.org/abs/2407.20756)|ACM MM 2025|[Code](https://github.com/starriver030515/synthvlm)|
|[Synthetic Visual Genome 2: Extracting Large-scale Spatio-Temporal Scene Graphs from Videos](https://arxiv.org/pdf/2602.23543)|arXiv 2026|-|
|[R1-SyntheticVL: Is Synthetic Data from Generative Models Ready for Multimodal Large Language Model?](https://arxiv.org/abs/2602.03300)|ICML 2026|[Code](https://github.com/jingyi0000/R1-SyntheticVL)|
