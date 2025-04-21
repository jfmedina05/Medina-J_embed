# Medina-J_embed
### 4/21/2025 Project Checkpoint: Optimized Embedded Model ###
** Lab Partners: Jaiden Medina and Ramiro Toledo **
- The lab partners Jaiden Medina and Ramiro Toledo worked with their Raspberry Pi, ID number .
- The initial model given to Jaiden Medina and Ramiro Toledo had an accuracy ~0.80. This was an NN model. The NN model was optimized by:
  - [x]: firstly, implementing a Standard Scaler to standardize the data and get rid of noise
  - [x]: Creating a Sliding window, similar to the base NN model but with a window size of 20
  - [x]: Increasing the training set size from 0.6 to 0.8 changing the size of the training set to 8899 from 6698
  - [x]: Architecturally, these models differ. Those differences being:
      - The optimized model had 2 Conv1D Layers compared to the initial model having one
      - The optimized model has two MaxPooling1D layers compared to the initial model having one
          - Deeper feature extraction due to the increased convolution and pooling
      - The optimized model has a Dropout Rate of 0.3 compated to the initial mdoel having a dropout rate of 0.2
      - The optimized model trained for 50 epochs rather than 15 epochs
          - Used the same optimizer (adam) and batch size (32)
      - K-Folds were implemented in hopes to reduce overfitting by splitting up the data and testing it seperatly.


The Model Accuracy's can be seen below:
- Initial Model Accuracy: ~0.80
- Optimized Model Accuracy: 0.98-0.99


The Model Size's can be seen below: 
- Initial Model Size:
- Optimized Model Size:
- Optimized Model TFlite Size: 


[x] Pi ID#: 
[x]: Summary of Optimizations
[x] Model Accuracy:
[x] Inference Time
