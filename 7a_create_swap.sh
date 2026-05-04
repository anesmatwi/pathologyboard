#!/bin/bash
# Exit immediately if a command exits with a non-zero status
set -e

echo "🛠️ Creating 64GB swap file. This may take a minute..."
sudo dd if=/dev/zero of=/swapfile bs=1G count=64 status=progress

echo "🔒 Setting secure permissions..."
sudo chmod 600 /swapfile

echo "⚙️ Formatting file as swap space..."
sudo mkswap /swapfile

echo "🚀 Turning on swap..."
sudo swapon /swapfile

echo "✅ Swap activated! Here are your new memory stats:"
free -h
