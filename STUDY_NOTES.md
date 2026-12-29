# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open `transfer.py` and find the line that answers it.

1. **What does "frozen backbone" mean in practice?** (`backbone_features`)
   The pretrained network runs in inference mode with no gradient updates; its penultimate layer output (512 numbers for ResNet18) is used as a feature vector, and a small classifier is trained on top.

2. **Why replace the classification head with `nn.Identity()`?**
   It turns the network into a feature extractor: the output becomes the pooled feature vector instead of 1,000 ImageNet class scores. `model.fc = nn.Identity()` is the standard trick for ResNet.

3. **Why does the code repeat the grayscale channel three times?** (`prep`)
   ImageNet models expect 3-channel input. Fashion-MNIST is 1-channel, so the channel is repeated to satisfy the architecture without changing the information.

4. **Why is the gain over raw pixels only 1.5 points?**
   Domain gap. ImageNet features encode colour photographs of objects; this dataset is small grayscale clothing silhouettes. Low-level filters transfer, high-level semantics transfer less.

5. **Where does transfer learning earn the most?** (`data-efficiency curve`)
   When labels are scarce. The gap was +2.7 points at 1,000 images and shrank to +1.5 at 4,000 - the backbone is doing work that would otherwise need labelled data.

6. **Why does the pixel baseline flatten between 2,000 and 4,000 images?**
   A linear model on raw pixels has limited capacity; once it has enough data to estimate its weights, more data does not help much. Feature quality, not data quantity, becomes the limit.

7. **What would fine-tuning change?**
   Instead of freezing, unfreeze some or all layers and train with a small learning rate. It usually beats frozen features - at the cost of GPU time, hyperparameter choices and a real risk of overfitting on small datasets.

8. **Why is the from-scratch CNN comparison slightly unfair?**
   It was trained for 5 epochs on 4,000 images with no augmentation or schedule, and its loss was still falling. A properly trained CNN would likely match or beat the frozen features, so the honest claim is about speed and data efficiency, not about ceilings.

9. **What is the practical workflow this suggests?**
   Extract features, fit a linear model, get a baseline in minutes. Then decide whether fine-tuning is worth the effort - and keep the frozen-feature number as the target to beat.

10. **When would you not use ImageNet features at all?**
    When a domain-matched pretrained model exists (medical imaging, satellite, audio), when the input is fundamentally different (tabular, text - use the appropriate encoder), or when the dataset is large enough that training from scratch is cheap.
