## How to use SafeScape

SafeScape predicts how safe women and men would **feel** at a spot on the NUST H-12 campus, from one photo. The scale is 1 (very unsafe) to 5 (very safe). It does not measure crime or actual danger.

### Rate a photo
1. Upload a campus photo and choose whether it was taken by **day** or at **night**. Phone photos are turned upright automatically, and very large photos are shrunk; unreadable files get a clear message.
2. Press **Predict**. You see the predicted share of women and men giving each rating, the average for each group, and the typical rating for day or night photos on campus (the simple baseline).
3. If the photo is one of the 612 survey photos, the real survey result is shown too.
4. Press **Why?** to see which parts of the photo move the prediction.
   - Each square of the photo is hidden in turn and the model is run again. Blue squares make the place look safer to the model and red squares make it look less safe.
   - This shows what the **model** responds to, not why people rated the photo as they did. Read only the strongest squares.
   - The scene cues (brightness, visual detail, sharpness) are measured from the pixels and compared with campus photos taken at the same time of day. The last column shows how strongly each cue went with people's ratings in our survey.
5. A new photo or a new day/night choice clears the old results.

### Demo photos
Photos from the test zone (Z4), which the model never saw during training. They were picked by a fixed rule: 5 random day photos, 5 random night photos, the 3 best predictions and the 3 worst. Click a photo to compare the model with the survey ratings.

### Same place, day and night
Eighteen spots were photographed both by day and at night. The two photos are nearby views of the same spot, not always taken from exactly the same point. Each rater saw only one photo of a spot. Pick a spot to compare day and night ratings for women and men, from the survey and from the model.

### Edit the photo
Change brightness, contrast, colour, warmth or blur and see how the prediction moves. Choosing a new photo resets the sliders. This shows how the model reacts to an edited image, not what a real change on campus would do. The unfamiliar-input warning still applies to edited photos.

### Campus map
Average ratings for each of the six zones, from the survey (observed) or the model (predicted), for women, men or the gap between them. Zones follow the project's zone rule: nearest campus landmark within 150 m, otherwise Z6. The shaded areas are the 150 m around each zone's landmarks; Z6 also covers everything further out, which is not shaded. Only zone averages are shown, never photo locations. Grey means fewer than 10 photos. Base map © OpenStreetMap contributors.

### Limits
- The ratings come from a survey of 601 raters at NUST H-12 (a convenience sample, December 2026).
- The model was trained on one campus only. The **unfamiliar input** warning fires on inputs far from the training photos (it flagged the survey's attention-check screens and the non-campus photos we tried), but ordinary street scenes from elsewhere may not trigger it, so do not rely on it as a filter. Blank or single-colour images are refused.
- The women-men gap for a single photo is close to the measurement floor, so read it as an average difference, not a property of that one photo.
- The photo model reads only the pixels. Your day/night choice sets the baseline, not the model's prediction. On the unseen test zone the simple day/night baseline was more accurate than the photo model.
- Camera and time of day are partly confounded in the training photos, and no response times were recorded in the survey.

### Starting the app
Python 3.12 or newer. From the `code/` folder:

```
python -m venv C:\Users\you\ssenv          (Windows; a short path avoids long-path errors)
C:\Users\you\ssenv\Scripts\activate
python -m pip install -r requirements.txt   (use python -m pip if pip.exe is blocked)
python -m app.app                           (then open http://127.0.0.1:7860)
```

On Linux or macOS: `python3 -m venv venv && . venv/bin/activate`, then the same last two lines. The first start downloads the CLIP weights (about 605 MB) before the page opens; later starts work offline. If the download stalls, set `HF_HUB_DISABLE_XET=1`. To run the tests without `make`: `python -m pytest -q tests`.
