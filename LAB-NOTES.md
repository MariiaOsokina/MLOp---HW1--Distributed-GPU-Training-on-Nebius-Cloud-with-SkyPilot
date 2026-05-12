## Summary: Distributed GPU Training on Nebius Cloud
https://gitlab.com/jadnov/nebius-academy-ddp - homework from Nebius course

This repository documents the implementation of distributed Large Language Model (LLM) training. The project focuses on scaling a 2.7B parameter model across multiple NVIDIA H100 GPUs using a cloud-native stack.

### 1. Cloud Hierarchy (Tenant & Project)
The infrastructure begins with a structural hierarchy. A Tenant represents the top-level organization account, while Projects serve as isolated environments. This ensures that resources like Kubernetes clusters and billing are compartmentalized and correctly parented within the cloud resource tree.
### 2. Hardware Foundations (Clusters & Nodes)
Computing power is delivered through Clusters—groups of interconnected Nodes. For this project, a Node Group was configured with two nodes, each providing a dedicated NVIDIA H100 GPU (80GB), 16 vCPUs, and high-speed local storage to handle massive model weights.
A Cluster is a collection of interconnected machines (nodes) that work together as a single, coordinated system.
A Node is a single machine (a Virtual Machine or a physical server) within the cluster.
A Pod is the smallest unit in Kubernetes. It is a "wrapper" around your running application (the Docker container).
### 3. Containerization (Docker)
Docker ensures the training environment is reproducible across different machines:
Dockerfile: The script used to install specialized libraries like transformers, accelerate, and peft.
Docker Image: A portable "snapshot" of the environment stored in a private Container Registry.
Docker Container: The isolated runtime instance where the Python training script actually executes on the GPU.
### 4. Orchestration (Kubernetes & SkyPilot)
The deployment is managed through two layers of orchestration:
Kubernetes (K8s): Acts as the "engine" that manages pod lifecycles, handles storage allocation, and restarts failed processes.
SkyPilot: Acts as the "pilot" or smart orchestrator. It uses a Task YAML to provision hardware, sync code, and manage the job.
Gang Scheduling: A critical mechanism where SkyPilot ensures both GPUs launch simultaneously. This prevents a "partial start," where one node waits indefinitely for a second node that never arrived.
### 5. Distributed Data Parallel (DDP)
Distributed Data Parallel is a technique used to train large models, such as facebook/opt-2.7b, across multiple GPUs simultaneously. Each GPU processes a separate batch of data and then synchronizes gradients via the torchrun utility and the nccl backend to ensure the model weights remain consistent across the entire cluster.
​DDP uses "All-Reduce":
Instead of sending everything to Rank 0, the nodes use a mathematical trick where they share pieces of their gradients with each other simultaneously (often in a "Ring" or "Tree" pattern).
​Node 0 and Node 1 talk to each other via NCCL.
​They average their gradients together.
​Crucially: After this communication is finished, both Node 0 and Node 1 have the exact same averaged gradients.
### 6. Communication (NCCL)
NCCL is the specialized communication protocol that allows NVIDIA GPUs to transfer data to one another with high bandwidth and low latency. By enabling NCCL_DEBUG: INFO, logs provide a detailed look at the network handshake and the initialization of the communication "rings" between the different nodes.
