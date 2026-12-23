import Constants from 'expo-constants';
import { Platform } from 'react-native';

// The backend runs on the same computer as the Expo server, so use that computer's address.
// This works in a browser and on a phone on the same Wi-Fi, with no IP address to edit.
const host =
  Platform.OS === 'web' && typeof window !== 'undefined'
    ? window.location.hostname
    : Constants.expoConfig?.hostUri?.split(':')[0];

export const API_URL = process.env.EXPO_PUBLIC_API_URL || `http://${host || 'localhost'}:5000`;
