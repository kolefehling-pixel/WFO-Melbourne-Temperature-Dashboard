
name: Run WFO Melbourne Temperature Dashboard Daily

on:
  schedule:
    # Run at 14:00 and 15:00 UTC; the local-time guard allows only 10 AM Eastern.
    - cron: '0 14,15 * * *'
  workflow_dispatch:

permissions:
  contents: write

concurrency:
  group: wfo-melbourne-temperature-dashboard
  cancel-in-progress: false

jobs:
  update-dashboard:
    runs-on: ubuntu-latest

    steps:
      - name: Check out the Temperature-Dashboard branch
        uses: actions/checkout@v4
        with:
          ref: Temperature-Dashboard
          fetch-depth: 0

      - name: Check Eastern local time
        id: localtime
        run: echo "hour=$(TZ=America/New_York date +%H)" >> "$GITHUB_OUTPUT"

      - name: Restore historical observation cache
        if: ${{ github.event_name != 'schedule' || steps.localtime.outputs.hour == '10' }}
        uses: actions/cache@v4
        with:
          path: Weather_Data_Cache
          key: weather-data-${{ runner.os }}-${{ github.run_id }}
          restore-keys: |
            weather-data-${{ runner.os }}-

      - name: Set up Python
        if: ${{ github.event_name != 'schedule' || steps.localtime.outputs.hour == '10' }}
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: pip

      - name: Install Python dependencies
        if: ${{ github.event_name != 'schedule' || steps.localtime.outputs.hour == '10' }}
        run: |
          python -m pip install --upgrade pip
          if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
          pip install pandas numpy requests urllib3 pyarrow rasterio pyproj shapely plotly scipy

      - name: Run data retrieval and statistics
        if: ${{ github.event_name != 'schedule' || steps.localtime.outputs.hour == '10' }}
        run: python run_dashboard.py

      - name: Generate and publish dashboard
        if: ${{ github.event_name != 'schedule' || steps.localtime.outputs.hour == '10' }}
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
        run: python create_dashboard.py

      - name: Publish refreshed CSV outputs to Temperature-Dashboard branch
        if: ${{ github.event_name != 'schedule' || steps.localtime.outputs.hour == '10' }}
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add -f outputs/*.csv
          if git diff --cached --quiet; then
            echo "No CSV output changes to publish."
          else
            git commit -m "Update daily climate and temperature statistics"
            git push origin HEAD:Temperature-Dashboard
          fi
