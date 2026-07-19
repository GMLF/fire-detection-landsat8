"""
Baixa os arquivos compactados do dataset (imagens Landsat-8 da América do Sul)
de um repositório público no Google Drive para uma pasta local.

Requer a biblioteca gdown (https://github.com/wkentaro/gdown).

Por padrão baixa o dataset completo da região configurada em REGIONS.
Para baixar apenas o subconjunto de amostras, defina DOWNLOAD_FULL_DATASET = False.
"""

import gdown
import os

DOWNLOAD_FULL_DATASET = True

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'compressed')

BASE_URL = 'https://drive.google.com/uc?id={}'

# IDs dos arquivos no Google Drive, por região (~13GB para South_America)
REGIONS = {
    'South_America': '1hnBUmYkvFYohTf9hTnKiyp2MXVevglK7',
}

SUBSET_SAMPLES = {
    'samples': '1gwQdhXrxCybcO16vem09DfW5fPadAA_p',
}

# Pasta separada para o subconjunto de amostras, para não confundir com o dataset completo
OUTPUT_SAMPLES = os.path.join(os.path.dirname(__file__), '..', 'dataset')

def download_file(file_id, output):
    url = BASE_URL.format(file_id)
    print('Downloading: {}'.format(url))
    gdown.download(url, output)


if __name__ == '__main__':

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    if DOWNLOAD_FULL_DATASET:
        for region in REGIONS:
            
            zip_file_name = '{}.zip'.format(region)
            output = os.path.join(OUTPUT_DIR, zip_file_name)

            download_file(REGIONS[region], output)

    else:
        zip_file_name = 'samples.zip'
        output = os.path.join(OUTPUT_SAMPLES, zip_file_name)

        download_file(SUBSET_SAMPLES['samples'], output)