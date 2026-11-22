# AI Assistant Service

An MLOps/LLMOps course project. It takes a base model and turns it into a deployed, monitored application.

## About the Project

In this project, we will:

1. Run a small language model (**Qwen3-1.7B-Base**).
2. Fine-tune it to follow instructions.
3. Serve the model and build an API around it.
4. Add caching, request limits, and failure handling.
5. Package the application with Docker and deploy it on Kubernetes.
6. Automate testing and deployment.
7. Monitor the service and check model quality.

## Stack

| Area | Tools |
|---|---|
| Model | Qwen3-1.7B-Base |
| ML fundamentals | scikit-learn, PyTorch |
| Fine-tuning | Hugging Face Transformers, Datasets, TRL, PEFT (LoRA) |
| Training environment | GPU notebook |
| Inference | llama.cpp (quantized GGUF model on CPU) |
| Application | FastAPI, Pydantic, HTTPX, Redis |
| Testing | pytest |
| Containers | Docker, Docker Compose |
| Orchestration | Kubernetes (local kind cluster) |
| Delivery | GitHub Actions, container registry, Argo CD, Kustomize, Sealed Secrets |
| Monitoring | Prometheus, Grafana, Alertmanager |
