# model-recipes

These are the recipes that I use to deploy models on my infra.

Running the script prompts you to choose a port and generate an API key to serve the model with and the option to pull the image. If [Y], it will pull the fresh recent image, if [N] it will use the current image on disk, or pull it if no image is present.

## Requirements

**Docker**

Debian/Ubuntu
https://docs.docker.com/engine/install/ubuntu/

## Recommendations

Models are pulled from Hugging Face. While it is not necessary, importing a HF token will greatly increase model weight download speeds.
Before running any script export your HF token as an environment variable.
```bash
export HF_TOKEN="your_huggingface_token"
```
