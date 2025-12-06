# DeepAmplitudeSwing

DeepAmplitudeSwing is a neural network designed for the characterization of ultrashort laser pulses. This project leverages state-of-the-art deep learning architectures to analyze and interpret laser pulse data with high precision and efficiency.

## Features
- **Multiple Architectures**: Includes support for ConvNeXt, EfficientNet, ResNet, Vision Transformers (ViT), and custom CNNs.
- **Configurable Training**: Easily modify training parameters and architectures via YAML configuration files.
- **Comprehensive Analysis**: Jupyter notebooks for exploratory data analysis and model evaluation.
- **Modular Design**: Clean and modular codebase for easy customization and extension.

## Project Structure
```
DeepAmplitudeSwing/
├── conf/                # Configuration files
│   ├── config.yaml      # Main configuration file
│   └── arch/            # Architecture-specific configs
├── notebooks/           # Jupyter notebooks for analysis
├── src/                 # Source code
│   ├── dataset.py       # Data loading and preprocessing
│   ├── logger.py        # Logging utilities
│   ├── loss.py          # Loss functions
│   ├── network.py       # Model definitions
│   ├── optimizer.py     # Optimizers
│   ├── trainer.py       # Training loop
│   └── arch/            # Architecture implementations
├── train.py             # Training script
├── inference.py         # Inference script
├── test.py              # Testing script
└── README.md            # Project documentation
```

## Getting Started

### Prerequisites
- Python 3.8+
- Recommended: Create a virtual environment

### Installation
1. Clone the repository:
   ```fish
   git clone https://github.com/yourusername/DeepAmplitudeSwing.git
   ```
2. Navigate to the project directory:
   ```fish
   cd DeepAmplitudeSwing
   ```
3. Install dependencies:
   ```fish
   pip install -r requirements.txt
   ```

### Usage
#### Training
To train a model, run:
```fish
python train.py --config conf/config.yaml
```

#### Inference
To perform inference, run:
```fish
python inference.py --input <input_file>
```

#### Testing
To test the model, run:
```fish
python test.py
```

## Contributing
Contributions are welcome! If you have ideas for improvements or new features, feel free to open an issue or submit a pull request.

## License
This project is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgments
- Thanks to the open-source community for providing tools and libraries that made this project possible.
- Special thanks to the contributors and collaborators who helped shape this project.

---

Happy coding! 🚀
