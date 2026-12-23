import { Stack } from 'expo-router';
import '../config/webAlert';
import { UploadProvider } from '../context/UploadContext';
import { AuthProvider } from '../context/AuthContext';

export default function RootLayout() {
  return (
    <AuthProvider>
      <UploadProvider>
        <Stack screenOptions={{ headerShown: false }} />
      </UploadProvider>
    </AuthProvider>
  );
}

