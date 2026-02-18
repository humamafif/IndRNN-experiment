import numpy as np
import pandas as pd

def export_directional_analysis(
    dates: np.ndarray,
    y_actual: np.ndarray, 
    y_prediction: np.ndarray,
    output_path: str = 'directional_analysis.csv',
    include_evaluation: bool = True
) -> pd.DataFrame:
    y_actual = np.asarray(y_actual).flatten()
    y_prediction = np.asarray(y_prediction).flatten()
    
    assert len(dates) == len(y_actual) == len(y_prediction), \
        "Dates, y_actual, dan y_prediction harus punya panjang yang sama!"
    
    n = len(y_actual)
    
    # Initialize lists untuk menyimpan data
    arah_actual = []
    arah_prediction = []
    evaluasi = []
    
    # Hitung arah untuk setiap timestep
    for i in range(n):
        if i == 0:
            arah_actual.append('-')
            arah_prediction.append('-')
            evaluasi.append('-')
        else:
            # Hitung arah actual
            if y_actual[i] > y_actual[i-1]:
                dir_actual = 'naik'
            elif y_actual[i] < y_actual[i-1]:
                dir_actual = 'turun'
            else:
                dir_actual = 'tetap'
            
            # Hitung arah prediction
            if y_prediction[i] > y_actual[i-1]:  # Prediksi dibanding actual sebelumnya
                dir_prediction = 'naik'
            elif y_prediction[i] < y_actual[i-1]:
                dir_prediction = 'turun'
            else:
                dir_prediction = 'tetap'
            
            arah_actual.append(dir_actual)
            arah_prediction.append(dir_prediction)
            
            # Evaluasi: benar atau salah
            if dir_actual == dir_prediction:
                evaluasi.append('benar')
            else:
                evaluasi.append('salah')
    
    # Buat DataFrame
    df_data = {
        'Tanggal': dates,
        'Close_Actual': y_actual,
        'Arah_Actual': arah_actual,
        'Close_Prediction': y_prediction,
        'Arah_Prediction': arah_prediction
    }
    
    if include_evaluation:
        df_data['Evaluasi'] = evaluasi
    
    df = pd.DataFrame(df_data)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    return df


def calculate_da_from_csv(csv_path: str) -> float:
    df = pd.read_csv(csv_path)
    evaluasi = df['Evaluasi'].iloc[1:]
    
    n_correct = (evaluasi == 'benar').sum()
    n_total = len(evaluasi)
    
    da = (n_correct / n_total) * 100
    return da