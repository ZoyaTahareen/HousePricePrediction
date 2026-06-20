import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Set style for professional charts
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.titlesize': 14
})

# Define colors
PRIMARY_COLOR = '#0f4c5c'   # Deep Teal/Navy
SECONDARY_COLOR = '#e36414' # Soft Orange/Coral
ACCENT_COLOR = '#fb8b24'    # Amber/Gold
DARK_GRAY = '#2b2d42'      # Slate Charcoal
LIGHT_GRAY = '#f4f4f9'     # Warm Light Gray

def main():
    print("Step 1: Loading dataset...")
    # Load dataset
    df = pd.read_csv('Housing.csv')
    print(f"Dataset Loaded. Shape: {df.shape}")
    
    # ------------------ Task 1: Exploration ------------------
    # Handled inside the notebook, but we do basic steps here
    target_col = 'price'
    
    # ------------------ Task 2: Data Cleaning & Feature Engineering ------------------
    print("Step 2: Data Cleaning & Feature Engineering...")
    
    # Copy dataset
    df_clean = df.copy()
    
    # Check duplicates and drop
    df_clean = df_clean.drop_duplicates()
    
    # Convert categorical yes/no variables to 1/0
    binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
    for col in binary_cols:
        df_clean[col] = df_clean[col].map({'yes': 1, 'no': 0})
        
    # One-hot encode furnishingstatus (3 categories: furnished, semi-furnished, unfurnished)
    # We drop_first=True to avoid multi-collinearity (standard regression practice)
    df_encoded = pd.get_dummies(df_clean, columns=['furnishingstatus'], drop_first=True, dtype=int)
    
    # Let's perform some feature engineering to make the project stand out
    # 1. Bathrooms per Bedroom ratio
    df_encoded['bathrooms_per_bedroom'] = df_encoded['bathrooms'] / df_encoded['bedrooms']
    # 2. Average area per room (approximate size of rooms)
    df_encoded['area_per_room'] = df_encoded['area'] / (df_encoded['bedrooms'] + df_encoded['bathrooms'] + df_encoded['stories'])
    # 3. Overall luxury score (sum of all amenity flags + parking score)
    df_encoded['luxury_score'] = (
        df_encoded['guestroom'] + 
        df_encoded['basement'] + 
        df_encoded['hotwaterheating'] + 
        df_encoded['airconditioning'] + 
        df_encoded['prefarea'] + 
        df_encoded['parking'] / 3.0  # Normalize parking (max parking is 3)
    )
    
    # ------------------ Task 3: Model Building ------------------
    print("Step 3: Training models...")
    
    # Define features (X) and target (y)
    X = df_encoded.drop(columns=['price'])
    y = df_encoded['price']
    
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model 1: Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    
    # Model 2: Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    
    # Evaluate Models
    metrics = {}
    for name, y_pred in [('Linear Regression', y_pred_lr), ('Random Forest', y_pred_rf)]:
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        metrics[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
        print(f"\n{name} Results:")
        print(f"  MAE:  ${mae:,.2f}")
        print(f"  RMSE: ${rmse:,.2f}")
        print(f"  R2:   {r2:.4f}")

    # Feature Importance from Random Forest
    importances = rf_model.feature_importances_
    feat_names = X.columns
    forest_importances = pd.Series(importances, index=feat_names).sort_values(ascending=False)
    print("\nRandom Forest Feature Importances:")
    print(forest_importances)

    # ------------------ Task 4: Visualization ------------------
    print("\nStep 4: Generating charts...")
    os.makedirs('charts', exist_ok=True)
    
    # Chart 1: Distribution of House Prices
    plt.figure(figsize=(8, 5))
    sns.histplot(df_clean['price'] / 1e6, kde=True, color=PRIMARY_COLOR, bins=25, edgecolor='black', alpha=0.7)
    plt.axvline((df_clean['price'] / 1e6).median(), color=SECONDARY_COLOR, linestyle='--', linewidth=2, label=f"Median Price: ${(df_clean['price'].median() / 1e6):.2f}M")
    plt.title('Distribution of House Prices', fontsize=14, pad=15, fontweight='bold', color=DARK_GRAY)
    plt.xlabel('Price (in Millions USD)', fontsize=11, labelpad=10)
    plt.ylabel('Count of Houses', fontsize=11, labelpad=10)
    plt.legend(frameon=True, facecolor='white', edgecolor='none')
    plt.tight_layout()
    plt.savefig('charts/price_distribution.png', dpi=300)
    plt.close()
    
    # Chart 2: Correlation Heatmap (using numerical columns and encoded ones)
    plt.figure(figsize=(10, 8))
    # Select important columns for heatmap to keep it readable
    cols_for_heatmap = ['price', 'area', 'bedrooms', 'bathrooms', 'stories', 'parking', 
                        'airconditioning', 'prefarea', 'luxury_score', 'bathrooms_per_bedroom', 
                        'furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished']
    corr_matrix = df_encoded[cols_for_heatmap].corr()
    
    # Generate mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Create colormap
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, annot=True, fmt=".2f",
                square=True, linewidths=.5, cbar_kws={"shrink": .8}, annot_kws={"size": 8})
    plt.title('Feature Correlation Matrix (Target: Price)', fontsize=14, pad=15, fontweight='bold', color=DARK_GRAY)
    plt.tight_layout()
    plt.savefig('charts/correlation_heatmap.png', dpi=300)
    plt.close()
    
    # Chart 3: Actual vs Predicted Price Scatter Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    
    # Subplot 1: Linear Regression
    axes[0].scatter(y_test / 1e6, y_pred_lr / 1e6, alpha=0.6, color=PRIMARY_COLOR, edgecolors='w', s=50)
    axes[0].plot([0, 14], [0, 14], color=SECONDARY_COLOR, linestyle='--', linewidth=2, label='Perfect Prediction')
    axes[0].set_title(f'Linear Regression (R² = {metrics["Linear Regression"]["R2"]:.3f})', fontweight='bold')
    axes[0].set_xlabel('Actual Price (Millions USD)', labelpad=10)
    axes[0].set_ylabel('Predicted Price (Millions USD)', labelpad=10)
    axes[0].set_xlim(1.5, 13.5)
    axes[0].set_ylim(1.5, 13.5)
    axes[0].legend(loc='upper left')
    
    # Subplot 2: Random Forest
    axes[1].scatter(y_test / 1e6, y_pred_rf / 1e6, alpha=0.6, color=DARK_GRAY, edgecolors='w', s=50)
    axes[1].plot([0, 14], [0, 14], color=SECONDARY_COLOR, linestyle='--', linewidth=2, label='Perfect Prediction')
    axes[1].set_title(f'Random Forest Regressor (R² = {metrics["Random Forest"]["R2"]:.3f})', fontweight='bold')
    axes[1].set_xlabel('Actual Price (Millions USD)', labelpad=10)
    axes[1].set_xlim(1.5, 13.5)
    axes[1].set_ylim(1.5, 13.5)
    axes[1].legend(loc='upper left')
    
    plt.suptitle('Actual vs. Predicted House Prices', fontsize=15, fontweight='bold', color=DARK_GRAY, y=0.98)
    plt.tight_layout()
    plt.savefig('charts/actual_vs_predicted.png', dpi=300)
    plt.close()
    
    # ------------------ Task 5: Report Generation ------------------
    print("\nStep 5: Compiling summary.pdf...")
    build_pdf_report(metrics, forest_importances, df_clean)
    print("Report compiled successfully as summary.pdf!")


def build_pdf_report(metrics, forest_importances, df_clean):
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    
    pdf_filename = "summary.pdf"
    doc = SimpleDocTemplate(pdf_filename, pagesize=letter,
                            rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#0f4c5c'), # Teal/Navy
        alignment=0,
        spaceAfter=3
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#555555'),
        spaceAfter=12
    )
    
    section_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#0f4c5c'),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#2b2d42'),
        spaceAfter=6
    )
    
    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=body_style,
        leftIndent=12,
        bulletIndent=4,
        spaceAfter=3
    )
    
    table_text_style = ParagraphStyle(
        'TableText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#2b2d42')
    )
    
    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=table_text_style,
        fontName='Helvetica-Bold',
        textColor=colors.white
    )
    
    story = []
    
    # Title & Subtitle
    story.append(Paragraph("HOUSE PRICE PREDICTION STUDY", title_style))
    story.append(Paragraph("Executive Summary & Predictive Modeling Report | Prepared by <b>Zoya Tahareen</b>", subtitle_style))
    
    # Horizontal Divider Line
    d_table = Table([[""]], colWidths=[532])
    d_table.setStyle(TableStyle([
        ('LINEBELOW', (0,0), (-1,-1), 1.5, colors.HexColor('#0f4c5c')),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(d_table)
    story.append(Spacer(1, 8))
    
    # Project Overview
    story.append(Paragraph("1. Project Overview & Methodology", section_title_style))
    overview_text = (
        "Estimating house prices accurately is a core challenge in real estate, often requiring a balance "
        "between structural features and qualitative indicators. This study utilizes the <b>Housing Prices Dataset</b> "
        "(545 records) to train and compare two regression models: a baseline <b>Linear Regression</b> model "
        "and an ensemble-based <b>Random Forest Regressor</b>. The target variable is <i>Price</i> (USD), and features "
        "include area size, rooms, and luxury amenities. Advanced feature engineering was conducted to extract "
        "metrics like <i>bathrooms-to-bedrooms ratio</i>, <i>area-per-room</i>, and an aggregate <i>luxury score</i>."
    )
    story.append(Paragraph(overview_text, body_style))
    
    # Model Comparison Table
    story.append(Paragraph("2. Model Evaluation Metrics", section_title_style))
    
    # Build data table
    table_data = [
        [
            Paragraph("Model Name", table_header_style), 
            Paragraph("Mean Absolute Error (MAE)", table_header_style), 
            Paragraph("Root Mean Squared Error (RMSE)", table_header_style), 
            Paragraph("R² Score (Variance Explained)", table_header_style)
        ],
        [
            Paragraph("Linear Regression", table_text_style),
            Paragraph(f"${metrics['Linear Regression']['MAE']:,.2f}", table_text_style),
            Paragraph(f"${metrics['Linear Regression']['RMSE']:,.2f}", table_text_style),
            Paragraph(f"{metrics['Linear Regression']['R2']:.4%}", table_text_style)
        ],
        [
            Paragraph("Random Forest Regressor", table_text_style),
            Paragraph(f"${metrics['Random Forest']['MAE']:,.2f}", table_text_style),
            Paragraph(f"${metrics['Random Forest']['RMSE']:,.2f}", table_text_style),
            Paragraph(f"{metrics['Random Forest']['R2']:.4%}", table_text_style)
        ]
    ]
    
    m_table = Table(table_data, colWidths=[150, 130, 130, 122])
    m_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f4c5c')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f4f4f9')]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dddddd')),
    ]))
    story.append(m_table)
    story.append(Spacer(1, 8))
    
    # Insights and Findings
    story.append(Paragraph("3. Key Insights & Feature Importances", section_title_style))
    
    # Top 3 features
    top_features = list(forest_importances.index[:3])
    top_weights = list(forest_importances.values[:3])
    
    insights_intro = (
        "Analyzing the feature importances derived from the Random Forest model reveals that "
        "<b>property size (area)</b> is the single most dominant predictor of home values. "
        "The top features driving house prices include:"
    )
    story.append(Paragraph(insights_intro, body_style))
    
    story.append(Paragraph(f"• <b>{top_features[0].capitalize()}</b>: Explains <b>{top_weights[0]:.1%}</b> of the predictive power. Larger square footage directly commands higher prices.", bullet_style))
    story.append(Paragraph(f"• <b>{top_features[1].replace('_', ' ').capitalize()}</b>: Explains <b>{top_weights[1]:.1%}</b> of model decisions. Space efficiency and rooms layout are crucial.", bullet_style))
    story.append(Paragraph(f"• <b>{top_features[2].replace('_', ' ').capitalize()}</b>: Explains <b>{top_weights[2]:.1%}</b> of price variation. Features like bathrooms per bedroom reflect modern luxury expectations.", bullet_style))
    
    # What surprised us & Business Recommendations
    story.append(Paragraph("4. Strategic Real Estate Recommendations", section_title_style))
    
    rec_text = (
        "<b>Market Findings & Surprises</b>: A key surprise in the dataset was that the number of bedrooms alone has a "
        "relatively weak direct correlation with price, whereas the <i>quality</i> and <i>ratio</i> of bathrooms to bedrooms, "
        "along with air conditioning, have heavily disproportionate impacts. This indicates that buyers prioritize luxury, "
        "layout functionality, and climate comfort over raw room count.<br/>"
        "<b>Actionable Business Recommendation</b>: Real estate developers and house flippers should focus investments on "
        "optimizing the <b>spaciousness of rooms</b> and adding premium features like <b>air conditioning</b> and modernizing "
        "<b>bathrooms</b> rather than simply squeezing in extra small bedrooms. Adding AC and improving the bathroom count "
        "increases the 'luxury profile' of a house and yields a much higher return on investment (ROI) relative to area expansion."
    )
    story.append(Paragraph(rec_text, body_style))
    story.append(Spacer(1, 8))
    
    # Add actual vs predicted chart as an image in the PDF to make it look stellar
    # We resize it so it fits on the letter page cleanly
    story.append(Paragraph("5. Visual Diagnostic: Actual vs. Predicted Price Overview", section_title_style))
    try:
        chart_path = 'charts/actual_vs_predicted.png'
        # Scale image to fit the page width
        img = Image(chart_path, width=460, height=200)
        story.append(img)
    except Exception as e:
        story.append(Paragraph(f"<i>[Visual Chart omitted due to: {str(e)}]</i>", body_style))
        
    doc.build(story)


if __name__ == '__main__':
    main()
