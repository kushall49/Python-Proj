import pandas as pd
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, LabelEncoder

def create_age_groups(df, age_col='Age', n_bins=4):
    """
    Create age groups using KBinsDiscretizer
    """
    kbd = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
    age_groups = kbd.fit_transform(df[[age_col]])
    return pd.Series(age_groups.ravel(), index=df.index, name='age_group')

def calculate_parent_edu_score(df, mother_edu_col='Mother_education', father_edu_col='Father_education'):
    """
    Calculate combined parental education score
    """
    # Convert education levels to numeric scores
    education_map = {
        'None': 0,
        'Primary': 1,
        'Secondary': 2,
        'High School': 3,
        'Bachelor': 4,
        'Master': 5,
        'PhD': 6
    }
    
    mother_score = df[mother_edu_col].map(education_map)
    father_score = df[father_edu_col].map(education_map)
    
    parent_score = (mother_score + father_score) / 2
    return parent_score.rename('parent_edu_score')

def calculate_course_intensity(df, course_cols):
    """
    Calculate course intensity based on number of courses and their difficulty
    """
    # Convert course grades to numeric scores
    grade_map = {
        'Fail': 0,
        'Poor': 1,
        'Adequate': 2,
        'Fair': 3,
        'Good': 4,
        'Very Good': 5,
        'Excellent': 6
    }
    
    # Convert course grades to numeric values
    course_scores = df[course_cols].apply(lambda x: x.map(grade_map))
    
    # Calculate intensity as sum of course scores
    course_intensity = course_scores.sum(axis=1)
    return course_intensity.rename('course_intensity')

def create_early_success_flag(df, grade_cols, threshold=0.7):
    """
    Create flag for early academic success
    """
    # Convert grades to numeric scores
    grade_map = {
        'Fail': 0,
        'Poor': 1,
        'Adequate': 2,
        'Fair': 3,
        'Good': 4,
        'Very Good': 5,
        'Excellent': 6
    }
    
    # Convert grades to numeric values
    numeric_grades = df[grade_cols].apply(lambda x: x.map(grade_map))
    
    # Calculate average grade in first semester
    early_grades = numeric_grades[grade_cols[:2]].mean(axis=1)
    
    # Normalize to 0-1 scale
    early_grades = early_grades / 6.0  # 6 is max score
    
    return (early_grades >= threshold).astype(int).rename('early_success_flag')

def engineer_features(df):
    """
    Main function to engineer all features
    """
    # Create age groups
    df['age_group'] = create_age_groups(df)
    
    # Calculate parental education score
    df['parent_edu_score'] = calculate_parent_edu_score(df)
    
    # Calculate course intensity (assuming course columns start with 'Course_')
    course_cols = [col for col in df.columns if col.startswith('Course_')]
    df['course_intensity'] = calculate_course_intensity(df, course_cols)
    
    # Create early success flag (assuming grade columns start with 'Grade_')
    grade_cols = [col for col in df.columns if col.startswith('Grade_')]
    df['early_success_flag'] = create_early_success_flag(df, grade_cols)
    
    return df 