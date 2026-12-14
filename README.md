# Spotify Popularity Prediction

Predicts how popular a song is from its audio features, using a random forest in scikit-learn. It prints the model's error and shows which features matter most.

I use this project to teach data science.

It adds two features to the data: the number of artists and the release month.

## Run it

1. Put a Spotify tracks dataset in this folder as `train.csv`. The data is not included here.
2. `pip install -r requirements.txt`
3. `python predict_popularity.py`

The file needs these columns: `artists`, `year`, `release_date`, `acousticness`, `danceability`, `duration_ms`, `energy`, `explicit`, `instrumentalness`, `key`, `liveness`, `loudness`, `mode`, `speechiness`, `tempo`, `valence`, `popularity`.

## AI help

I wrote this project with help from AI.

## License

MIT. See [LICENSE](LICENSE).
