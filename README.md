# Digit Lab

Draw a digit and watch a small neural network read your handwriting. This is the Python demo from the Bwinex tutorial.

## [Download Digit Lab for Windows (64-bit)](https://github.com/huzbag/digit-lab/releases/latest/download/Digit-Lab-Windows-x64.zip)

For Windows 10 or 11 on Intel or AMD x64 PCs. The release ZIP includes Python and the libraries. No separate installation or sign-in is needed. Use the download link above. GitHub's green Code button downloads only the source.

1. Open Downloads. Right-click **Digit-Lab-Windows-x64.zip**, select **Extract All**, then **Extract**.
2. Open the extracted folder and double-click **Start.cmd** (shown as **Start** if extensions are hidden). Leave the console open while the app runs.
3. Draw one large digit in the white square. Click **Train** once and wait for **20 / 20**.
4. Click **Clear drawing** between digits. Try writing a seven with and without a crossbar. **Reset model** forgets the training. Closing the app also clears it.

The model trains locally on 1,437 labeled digits and checks accuracy on 360 held-out examples. The score beside your drawing is for a single guess. The model always chooses a digit, even for a triangle. It does not save drawings or use them for training.

## Run the source yourself

With 64-bit Python 3.11 and Tk installed, open a terminal in the source folder and run:

    python -m pip install --target packages -r requirements.txt
    python digit_lab.py

The code uses scikit-learn's [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), derived from [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by E. Alpaydin and C. Kaynak. The release includes third-party notices in runtime and packages.
