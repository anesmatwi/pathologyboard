#!/bin/bash
# Exit immediately if a command exits with a non-zero status
set -e

echo "🧹 Deactivating swap space (this might take a few seconds)..."
sudo swapoff /swapfile

echo "🗑️ Deleting the 64GB file to free up hard drive space..."
sudo rm /swapfile

echo "✅ Cleanup complete! Here are your restored memory stats:"
free -h
