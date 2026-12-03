# model-recipes

These are the recipes that I use to deploy models on my infra.

All scripts use port 8000 for serving the endpoint by default. Modify this to your needs and if you are running multiple instances.

## Requirements

**Docker**

Debian/Ubuntu
```bash
sudo apt install docker
```

## Recommendations

Models are pulled from Hugging Face. While it is not necessary, importing a HF token will greatly increase model weight download speeds.
Before running any script export your HF token as an environment variable.
```bash
export HF_TOKEN="your_huggingface_token"
```
