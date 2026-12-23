import { Alert, Platform } from 'react-native';

// In a browser, react-native-web's Alert.alert does nothing, so every message is lost.
// Show the browser's own pop-up instead. Phones keep the normal native alert.
if (Platform.OS === 'web') {
  Alert.alert = (title, message, buttons) => {
    const text = [title, message].filter(Boolean).join('\n\n');
    const cancel = buttons?.find(b => b.style === 'cancel');
    const action = buttons?.find(b => b.style !== 'cancel');

    if (cancel && action) {
      if (window.confirm(text)) action.onPress?.();
      else cancel.onPress?.();
    } else {
      window.alert(text);
      action?.onPress?.();
    }
  };
}
