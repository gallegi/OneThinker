#!/bin/bash
# Script to pull EasyR1 pre-built Docker container and convert to Singularity image
# Run this on a node with Singularity/Apptainer installed

set -e

CONTAINER_DIR="/weka/lensch/lhr294/SAM3_VLM"
CONTAINER_NAME="easyr1.sif"
DOCKER_IMAGE="docker://hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0"

echo "=========================================="
echo "Pulling EasyR1 Singularity Container"
echo "=========================================="

# Check for singularity/apptainer
if command -v apptainer &> /dev/null; then
    SINGULARITY_CMD="apptainer"
    echo "Found: apptainer"
elif command -v singularity &> /dev/null; then
    SINGULARITY_CMD="singularity"
    echo "Found: singularity"
else
    echo "ERROR: Neither singularity nor apptainer found!"
    echo "Please run this script on a node with Singularity/Apptainer installed"
    exit 1
fi

# Create directory if it doesn't exist
mkdir -p "${CONTAINER_DIR}"
cd "${CONTAINER_DIR}"

# Check if container already exists
if [ -f "${CONTAINER_NAME}" ]; then
    echo "WARNING: Container ${CONTAINER_NAME} already exists!"
    read -p "Do you want to overwrite it? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Aborted."
        exit 0
    fi
    rm -f "${CONTAINER_NAME}"
fi

echo "Pulling container from: ${DOCKER_IMAGE}"
echo "This may take several minutes depending on network speed..."
echo ""

# Pull the container
${SINGULARITY_CMD} pull "${CONTAINER_NAME}" "${DOCKER_IMAGE}"

if [ -f "${CONTAINER_NAME}" ]; then
    echo ""
    echo "=========================================="
    echo "SUCCESS: Container created!"
    echo "Location: ${CONTAINER_DIR}/${CONTAINER_NAME}"
    echo "Size: $(du -h ${CONTAINER_NAME} | cut -f1)"
    echo "=========================================="
else
    echo "ERROR: Failed to create container!"
    exit 1
fi
