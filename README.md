# EfficientML labs

My solutions to the labs of **MIT 6.5940 EfficientML.ai** (TinyML and efficient deep learning).
Each lab has its own folder with the completed notebook (outputs included) and a README covering the method, the results and what I learned.

## Labs

| Lab | Topic | Key result | Folder |
|-----|-------|------------|--------|
| 4 | LLM quantization: linear quantization and AWQ on OPT-1.3B | 3-bit OPT-1.3B: perplexity 123.88 → **17.91** with AWQ (FP32: 14.47), ~10× smaller | [lab4-llm-quantization](lab4-llm-quantization/) |

## Running the notebooks

The notebooks are written for **Google Colab with a GPU** (a T4 is enough). Open a notebook in Colab, set
*Runtime → Change runtime type → GPU*, and run the cells from top to bottom. The first cell installs the
dependencies, and models and datasets are downloaded from the Hugging Face Hub automatically.

## Credits

The lab material, starter code and tests come from the
[MIT HAN Lab](https://hanlab.mit.edu/) course [6.5940 EfficientML.ai](https://efficientml.ai/).
The code inside the `YOUR CODE` blocks, the written answers and the extra experiments are my own work.
