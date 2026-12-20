import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "packages"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Each example is 64 brightness values and a label from 0 to 9.
pixels, labels = load_digits(return_X_y=True)
X, test, y, answers = train_test_split(pixels / 16, labels, test_size=0.2,
                                       stratify=labels, random_state=42)

def learn():
    model = MLPClassifier(hidden_layer_sizes=(64,), random_state=42,
                          batch_size=64, learning_rate_init=0.005)
    for epoch in range(1, 21):
        model.partial_fit(X, y, classes=np.arange(10))
        yield epoch, model, model.score(test, answers)

def simplify(image):
    if not image.getbbox():
        return None
    crop = image.crop(image.getbbox())
    width = max(2, min(8, round(8*crop.width/crop.height)))
    small = Image.new("L", (8,8))
    small.paste(crop.resize((width,8), Image.Resampling.BOX), ((8-width)//2,0))
    return np.array(small)/255

paper = "#faf8f2"
ink = "#22231f"
green = "#00644c"
root = tk.Tk()
root.title("Digit Lab")
root.configure(bg=paper, padx=32, pady=24)
def label(text,row,col,size=15,span=1):
    widget=tk.Label(root,text=text,bg=paper,fg=ink,font=("Segoe UI",size,"bold"))
    widget.grid(row=row,column=col,columnspan=span,pady=9)
    return widget

label("Can a computer read your handwriting?",0,0,24,3)
for i,name in enumerate(["Draw a digit","What the model sees","Model prediction"]):
    label(name,1,i)
def canvas(col,color):
    c=tk.Canvas(root,width=280,height=280,bg=color,highlightthickness=0)
    c.grid(row=2,column=col,padx=12)
    return c
pad=canvas(0,"white")
grid=canvas(1,ink)
result=canvas(2,"#e1efe6")
status=label("Train on 1,437 examples. Test on 360 unseen digits.",3,0,15,3)
image=Image.new("L",(280,280))
brush=ImageDraw.Draw(image)
model=None
last=None
def refresh():
    a=simplify(image)
    grid.delete("all")
    result.delete("all")
    if a is not None:
        for (r,c),value in np.ndenumerate(a):
            shade=round(value*255)
            x,y0=c*35,r*35
            grid.create_rectangle(x,y0,x+35,y0+35,fill="#" + ("%02x"%shade)*3,outline="#444")
            grid.create_text(x+17,y0+17,text=str(round(value*100)),fill="black" if shade>130 else "white")
    msg="Draw a digit" if a is None else "Click Train"
    if model is not None and a is not None:
        scores=model.predict_proba(a.reshape(1,64))[0]
        result.create_text(140,110,text=str(scores.argmax()),font=("Segoe UI",92,"bold"),fill=green)
        msg=f"Model score  {scores.max():.1%}"
    result.create_text(140,230,text=msg,font=("Segoe UI",15),fill=green)
def draw(e,start=False):
    global last
    x,y0=e.x,e.y
    old=(x,y0) if start or last is None else last
    brush.line([old,(x,y0)],fill=255,width=36)
    brush.ellipse((x-18,y0-18,x+18,y0+18),fill=255)
    pad.create_line(*old,x,y0,width=36,fill=ink,capstyle=tk.ROUND)
    pad.create_oval(x-18,y0-18,x+18,y0+18,fill=ink,outline="")
    last=(x,y0)
    refresh()
def clear():
    image.paste(0,(0,0,280,280))
    pad.delete("all")
    refresh()
def reset():
    global model
    model=None
    status.config(text="Train on 1,437 examples. Test on 360 unseen digits.")
    refresh()
def train():
    for b in buttons[1:]: b.config(state="disabled")
    rounds=learn()
    def step():
        global model
        n,model,accuracy=next(rounds)
        status.config(text=f"Training pass {n} / 20     •     Accuracy on 360 unseen digits   {accuracy:.1%}")
        refresh()
        if n<20: root.after(300,step)
        else:
            for b in buttons[1:]: b.config(state="normal")
    step()
pad.bind("<Button-1>",lambda e:draw(e,True))
pad.bind("<B1-Motion>",draw)
buttons=[]
for i,(text,command) in enumerate([("Clear drawing",clear),("Train",train),("Reset model",reset)]):
    b=tk.Button(root,text=text,command=command,bg=green,fg="white",font=("Segoe UI",14,"bold"),width=17,relief="flat",pady=6)
    b.grid(row=4,column=i)
    buttons.append(b)
label("Grid brightness ranges from 0 to 100. Your drawings are used for testing only.",5,0,11,3)
refresh()
if "--test" in sys.argv:
    root.withdraw()
    from types import SimpleNamespace
    for x,v in [(60,50),(220,50),(110,235)]: draw(SimpleNamespace(x=x,y=v))
    for n,model,accuracy in learn():
        if n in (1,20): print(n,accuracy)
    refresh()
    print(result.itemcget(result.find_all()[0],"text"))
    clear()
    reset()
    root.destroy()
else:
    root.mainloop()
