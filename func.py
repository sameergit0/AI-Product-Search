import pandas as pd
import requests
import json
import os
from datetime import datetime

def fetch_and_convert_to_csv():
    """
    Fetches product data from a specified API, converts it to a pandas DataFrame,
    and saves it as a dated CSV file in the same directory as this script.
    """
    api_url = "https://apiv4.goqii.com/store/product_search_list_python/?goqiiUserId=113456"
    
    script_dir = os.path.dirname(os.path.abspath(__file__))

    today = datetime.now()
    date_str = today.strftime('%d_%m_%y')

    file_name = f"product_{date_str}.csv"
    file_path = os.path.join(script_dir, file_name)
    
    try:
        print("Fetching data from API...")
        response = requests.get(api_url)
        response.raise_for_status()
        data = response.json()
        
        if "data" in data and isinstance(data["data"], list):
            product_data = data["data"]
            
            df = pd.DataFrame(product_data)

            df.to_csv(file_path, index=False)
            print(f"Successfully saved data to {file_path}")
        else:
            print("Error: 'data' key not found in API response or is not a list.")
            
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data from the API: {e}")
    except json.JSONDecodeError:
        print("Error: Could not decode JSON from the API response.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

fetch_and_convert_to_csv()