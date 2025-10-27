# 🔹 **VisionTalk – The Lip Reading AI**

### 🧠 **Description**

**VisionTalk** is an AI-powered system that can understand spoken words by analyzing **lip movements** — even without sound.
It combines **3D Convolutional Vision Transformers (3DCvT-II)** for visual feature extraction and **BiGRU** for temporal sequence learning to accurately recognize words from **silent video clips**.

This project demonstrates how deep learning and computer vision can be integrated to enable **visual speech recognition** — a step toward assistive technologies for people with hearing or speech impairments.

---

## 🚀 **Key Features**

* 🎥 Processes **silent video inputs** and predicts corresponding spoken text.
* 🧩 Uses **3D Convolutional Vision Transformer (3DCvT-II)** as the visual feature extractor.
* 🔁 Incorporates **BiGRU (Bidirectional GRU)** for temporal pattern understanding.
* 🔡 Trained using **CTC Loss** for sequence alignment between frames and characters.
* 🧠 Preprocessing via **MediaPipe FaceMesh** for accurate mouth-region detection.
* 🌐 Integrated with a **Flask web app** for easy user interaction and live inference.
* ⚡ Efficient inference through optimized PyTorch model and GPU support.

---

## 🧩 **Tech Stack**

| Category                    | Technologies               |
| --------------------------- | -------------------------- |
| **Programming Language**    | Python                     |
| **Deep Learning Framework** | PyTorch                    |
| **Model Architecture**      | 3DCvT-II + BiGRU           |
| **Frontend**                | HTML, CSS, JavaScript      |
| **Backend**                 | Flask                      |
| **Preprocessing**           | MediaPipe FaceMesh, OpenCV |
| **Dataset**                 | GRID Corpus                |
| **Loss Function**           | CTC Loss                   |
| **Deployment**              | Local Flask App            |

---

## ⚙️ **How It Works**

1. **Video Input**  
   The user uploads a silent video (e.g., `.mp4`) containing a person speaking.

2. **Face and Lip Detection**  
   The system uses **MediaPipe FaceMesh** to extract and crop the mouth region from each frame.

3. **Frame Preprocessing**  
   Frames are resized (88×88), normalized, and converted into a temporal tensor of shape `(T, C, H, W)`.

4. **Feature Extraction (3DCvT-II)**  
   The **3D Convolutional Vision Transformer** captures spatiotemporal features from the sequence of mouth frames.

5. **Sequence Modeling (BiGRU)**  
   The **Bidirectional GRU** learns temporal dependencies to interpret the sequence of visual embeddings into text tokens.

6. **Prediction (CTC Decoding)**  
   Using **CTC decoding**, the system maps model outputs to the most likely text sequence.

7. **Result Display**  
   The predicted text (transcript) is displayed on the web interface in real time.

---

## 🧪 **Training Summary**

* **Dataset:** GRID Corpus (34 speakers, 33 words vocabulary)  
* **Input:** 75 frames per clip (25 FPS, grayscale mouth crops)  
* **Optimizer:** AdamW (lr=6e-4)  
* **Loss:** CTC Loss  
* **Epochs:** 120  
* **Batch Size:** 32  
* **Scheduler:** Cosine Warmup + Plateau  
* **Evaluation Metric:** Word Error Rate (WER), Character Error Rate (CER)

---

## 💻 **Folder Structure**

```
./
│   ├── app.py
│   ├── convert_videos.py
│   ├── inference.py
│   ├── show.py
│   ├── checkpoints/
│   │   ├── best_wer.pth
│   │   ├── last_checkpoint.pth
│   ├── configs/
│   │   ├── grid_config.py
│   ├── datasets/
│   │   ├── grid_dataset.py
│   ├── models/
│   │   ├── backend_bigru.py
│   │   ├── frontend3dcvt.py
│   │   ├── lipreading_model.py
│   ├── scripts/
│   │   ├── build_labels.py
│   │   ├── create_file2text.py
│   │   ├── preprocess_dlib.py
│   │   ├── split_dataset.py
│   ├── tests/
│   │   ├── evaluate_final.py
│   ├── train/
│   │   ├── train_final.py
│   ├── utils/
│   │   ├── augmentations.py
│   │   ├── decoding.py
│   │   ├── train_utils.py
```

---

## 🧠 **Model Overview**

```
Input Video  →  FaceMesh →  3DCvT-II  →  BiGRU  →  CTC Decoder  →  Predicted Text
```

* **3DCvT-II:** Extracts spatial + temporal visual features.  
* **BiGRU:** Understands time-based dependencies.  
* **CTC:** Aligns varying input/output lengths.

---

## 🧩 **Use Cases**

* 👂 Assistive systems for hearing-impaired communication.  
* 🎥 Silent video captioning and subtitle generation.  
* 🧑‍💻 Human-computer interaction using visual speech.

---

## 📈 **Future Improvements**

* Introduce attention-based transformers in the backend.  
* Expand dataset beyond GRID for multilingual lip reading.  
* Optimize inference for real-time mobile deployment.

---

## 👨‍💻 **Author**

**Rakesh Poojary**  
Computer Science Engineer | AI & Deep Learning Enthusiast  
📧 [rakeshpoojary850@gmail.com](mailto:rakeshpoojary850@gmail.com)  
🔗 [GitHub](https://github.com/me-As-Raki) • [LinkedIn](https://linkedin.com/in/rakesh-poojaryy)
